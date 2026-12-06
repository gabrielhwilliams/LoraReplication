import argparse
import json
import os
import re
import time
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import Adafactor, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from lora import apply_lora


def extract_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def extract_pred(generated_text: str) -> str:
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", generated_text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", generated_text)
    return nums[-1].replace(",", "").strip() if nums else ""


class GSM8KTrainDataset(Dataset):
    def __init__(self, split_ds, tokenizer, max_len: int = 512):
        self.samples = []
        for row in split_ds:
            prompt = f"Question: {row['question'].strip()}\nAnswer:"
            target = f" {row['answer'].strip()}{tokenizer.eos_token}"
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            t_ids = tokenizer.encode(target, add_special_tokens=False)
            ids = (p_ids + t_ids)[:max_len]
            labels = ([-100] * len(p_ids) + t_ids)[:max_len]
            self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for ids, lbls in batch:
        pad = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn_mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbls + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn_mask, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_gsm8k(model, test_ds, tokenizer, device, batch_size: int = 32, max_samples: int = 500):
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    rows = [test_ds[i] for i in range(min(max_samples, len(test_ds)))]
    correct = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [f"Question: {r['question'].strip()}\nAnswer:" for r in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for idx, r in enumerate(chunk):
            gen_text = tokenizer.decode(out[idx][prompt_len:], skip_special_tokens=True)
            if extract_pred(gen_text) == extract_gold(r["answer"]):
                correct += 1

    tokenizer.padding_side = orig_padding_side
    return round(100.0 * correct / len(rows), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--mode", choices=["full_ft", "lora"], required=True)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results_dir", default="/tmp/ghw8073/results_qwen")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_dir, exist_ok=True)

    if args.lr is None:
        args.lr = 2e-5 if args.mode == "full_ft" else 2e-4

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, use_kernels=False
    ).to(device)
    model.config.use_cache = False

    if args.mode == "lora":
        model = apply_lora(
            model,
            target_modules=tuple(args.targets),
            r=args.r,
            alpha=args.alpha,
            dropout=0.05,
            unfreeze_head=False,
        )
        model.enable_input_require_grads()

    if args.mode == "full_ft":
        model.model.embed_tokens.weight.requires_grad = False
    model.gradient_checkpointing_enable()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    raw = load_dataset("openai/gsm8k", "main")
    train_ds = GSM8KTrainDataset(raw["train"], tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    trainable_list = [p for p in model.parameters() if p.requires_grad]
    if args.mode == "full_ft":
        optimizer = Adafactor(
            trainable_list,
            lr=args.lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_list, lr=args.lr, weight_decay=0.01, foreach=False)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )

    target_tag = "all" if args.mode == "full_ft" else "".join(t.replace("_proj", "") for t in args.targets)
    run_id = f"qwen2.5-3b_{args.mode}_{target_tag}_r{args.r}_s{args.seed}"

    torch.cuda.reset_peak_memory_stats(device)
    history = []
    best_acc = -1.0

    zs_acc = evaluate_gsm8k(model, raw["test"], tokenizer, device, max_samples=args.eval_samples)
    print(f"[{run_id}] Zero-shot GSM8K acc: {zs_acc:.2f}%")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, (input_ids, attn_mask, labels) in enumerate(train_loader, 1):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)

            loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss
            (loss / args.grad_accum).backward()
            running_loss += loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.cuda.empty_cache()
                torch.nn.utils.clip_grad_norm_(trainable_list, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        acc = evaluate_gsm8k(model, raw["test"], tokenizer, device, max_samples=args.eval_samples)
        elapsed = round(time.time() - t0, 1)
        avg_loss = round(running_loss / len(train_loader), 4)
        history.append({"epoch": epoch, "loss": avg_loss, "gsm8k_acc": acc, "sec": elapsed})
        print(f"[{run_id}] Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | gsm8k_acc={acc:.2f}% | {elapsed}s")

        if acc > best_acc:
            best_acc = acc
            if args.mode == "lora":
                adapter_state = {
                    k: v.cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k
                }
                torch.save(adapter_state, os.path.join(args.results_dir, f"{run_id}_adapter.pt"))

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    summary = {
        "run_id": run_id,
        "model": args.model,
        "mode": args.mode,
        "targets": args.targets if args.mode == "lora" else ["all"],
        "r": args.r,
        "alpha": args.alpha,
        "lr": args.lr,
        "total_params": total_params,
        "lora_params": trainable_params if args.mode == "lora" else 0,
        "trainable_params": trainable_params,
        "zero_shot_acc": zs_acc,
        "best_score": best_acc,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
    }
    with open(os.path.join(args.results_dir, f"{run_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()