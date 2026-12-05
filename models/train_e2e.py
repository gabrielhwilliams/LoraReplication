import argparse
import json
import os
import time
from collections import defaultdict

import sacrebleu
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from lora import apply_lora


def build_e2e_examples(split_ds, tokenizer, max_length: int = 256):
    examples = []
    for row in split_ds:
        prompt = f"{row['meaning_representation']} => "
        target = f"{row['target']}{tokenizer.eos_token}"

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)

        input_ids = (prompt_ids + target_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]

        examples.append({"input_ids": input_ids, "labels": labels})
    return examples


def group_e2e_references(split_ds):
    grouped = defaultdict(list)
    for row in split_ds:
        mr = row["meaning_representation"]
        if row.get("target") and row["target"] not in grouped[mr]:
            grouped[mr].append(row["target"])
        for ref in row.get("references") or []:
            if ref and ref not in grouped[mr]:
                grouped[mr].append(ref)
    return list(grouped.items())


def evaluate_nlg(model, tokenizer, grouped_eval, device, batch_size: int = 16, num_beams: int = 5):
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # Left-pad for batched beam search generation
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    preds = []
    refs_per_item = [refs for _, refs in grouped_eval]
    prompts = [f"{mr} => " for mr, _ in grouped_eval]

    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]

            gen_ids = model.generate(
                **enc,
                max_new_tokens=80,
                num_beams=num_beams,
                no_repeat_ngram_size=4,
                early_stopping=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for seq in gen_ids:
                text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                preds.append(text)

    tokenizer.padding_side = orig_padding_side

    # Multi-reference corpus BLEU (transpose list of reference lists for sacrebleu)
    max_refs = max(len(r) for r in refs_per_item)
    ref_streams = [
        [refs[idx] if idx < len(refs) else refs[0] for refs in refs_per_item]
        for idx in range(max_refs)
    ]
    bleu = sacrebleu.corpus_bleu(preds, ref_streams).score

    # Multi-reference ROUGE-L (max F-measure across valid references per item)
    rouge_l_scores = []
    for pred, refs in zip(preds, refs_per_item):
        best_r = max(scorer.score(ref, pred)["rougeL"].fmeasure for ref in refs)
        rouge_l_scores.append(best_r * 100.0)
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)

    return {"bleu": round(bleu, 2), "rouge_l": round(rouge_l, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai-community/gpt2-medium")
    parser.add_argument("--mode", default="lora", choices=["full_ft", "lora"])
    parser.add_argument("--r", type=int, default=4)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--targets", nargs="+", default=["c_attn"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split", default="test", choices=["validation", "test"])
    parser.add_argument("--num_beams", type=int, default=5)
    parser.add_argument("--results_dir", default="/tmp/ghw8073/results_e2e")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    # Hu et al. (2021) Table 11: lr=2e-4 for GPT-2 LoRA, lr=5e-5 for Full FT
    lr = args.lr if args.lr is not None else (5e-5 if args.mode == "full_ft" else 2e-4)
    
    raw = load_dataset("GEM/e2e_nlg", revision="refs/convert/parquet")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    train_data = build_e2e_examples(raw["train"], tokenizer)
    eval_grouped = group_e2e_references(raw[args.eval_split])

    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, use_kernels=False
    ).to(device)
    model.config.use_kernels = False
    model.config.pad_token_id = tokenizer.eos_token_id

    if args.mode == "lora":
        model = apply_lora(
            model,
            target_modules=args.targets,
            r=args.r,
            alpha=args.alpha,
            dropout=0.1,
            unfreeze_head=False,  # GPT-2 ties lm_head to frozen wte; keep frozen
        )

    lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=500, num_training_steps=total_steps
    )

    model_tag = args.model.split("/")[-1]
    target_tag = "".join(args.targets) if args.mode == "lora" else "all"
    run_id = f"e2e_{model_tag}_{args.mode}_{target_tag}_r{args.r}_s{args.seed}"
    os.makedirs(args.results_dir, exist_ok=True)

    torch.cuda.reset_peak_memory_stats(device)
    best_bleu = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            total_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_time = time.time() - t0
        scores = evaluate_nlg(
            model, tokenizer, eval_grouped, device, batch_size=32, num_beams=args.num_beams
        )

        if scores["bleu"] >= best_bleu:
            best_bleu = scores["bleu"]
            if args.mode == "lora":
                adapter_state = {
                    k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k
                }
                torch.save(adapter_state, os.path.join(args.results_dir, f"{run_id}_adapter.pt"))

        history.append({
            "epoch": epoch,
            "loss": round(total_loss / len(train_loader), 4),
            "time_sec": round(epoch_time, 2),
            **scores,
        })
        print(f"[{run_id}] Epoch {epoch}/{args.epochs} | {scores} | {epoch_time:.1f}s")

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    summary = {
        "run_id": run_id,
        "model": args.model,
        "mode": args.mode,
        "r": args.r if args.mode == "lora" else None,
        "alpha": args.alpha if args.mode == "lora" else None,
        "targets": args.targets if args.mode == "lora" else "all",
        "lora_params": lora_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_bleu": best_bleu,
        "history": history,
    }
    with open(os.path.join(args.results_dir, f"{run_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()