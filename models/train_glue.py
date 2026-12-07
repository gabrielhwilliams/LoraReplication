import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from lora import apply_lora, LoRALinear
import argparse
import json
import os
import time
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    set_seed,
)
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

def compute_glue_metrics(task: str, preds, refs) -> dict:
    if task == "cola":
        return {"matthews_correlation": float(matthews_corrcoef(refs, preds))}
    acc = float(accuracy_score(refs, preds))
    if task == "mrpc":
        return {"accuracy": acc, "f1": float(f1_score(refs, preds))}
    return {"accuracy": acc}

TASK_KEYS = {
    "mrpc": ("sentence1", "sentence2"),
    "rte": ("sentence1", "sentence2"),
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "qnli": ("question", "sentence"),
    "mnli": ("premise", "hypothesis"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="FacebookAI/roberta-large")
    parser.add_argument("--task", default="mrpc", choices=list(TASK_KEYS.keys()))
    parser.add_argument("--mode", default="lora", choices=["full_ft", "lora"])
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--targets", nargs="+", default=["query", "value"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    lr = args.lr if args.lr is not None else (2e-5 if args.mode == "full_ft" else 3e-4)

    raw = load_dataset("nyu-mll/glue", args.task)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    k1, k2 = TASK_KEYS[args.task]

    def tokenize_fn(batch):
        if k2 is None:
            return tokenizer(batch[k1], truncation=True, max_length=128)
        return tokenizer(batch[k1], batch[k2], truncation=True, max_length=128)

    encoded = raw.map(tokenize_fn, batched=True)
    encoded = encoded.rename_column("label", "labels")
    cols = ["input_ids", "attention_mask", "labels"]
    encoded.set_format("torch", columns=cols)

    val_split = "validation_matched" if args.task == "mnli" else "validation"

    def collate_fn(batch):
        return tokenizer.pad(batch, padding=True, return_tensors="pt")

    train_loader = DataLoader(encoded["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(encoded[val_split], batch_size=32, shuffle=False, collate_fn=collate_fn)

    num_labels = 3 if args.task == "mnli" else 2
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels, dtype=(torch.float32 if args.mode == "full_ft" else torch.bfloat16)
    ).to(device)

    if args.mode == "lora":
        model = apply_lora(model, target_modules=args.targets, r=args.r, alpha=args.alpha)

    lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.06 * total_steps), num_training_steps=total_steps
    )

    torch.cuda.reset_peak_memory_stats(device)
    best_metric = -1.0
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

        model.eval()
        all_preds, all_refs = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds = torch.argmax(logits, dim=-1)
                all_preds.extend(preds.cpu().tolist())
                all_refs.extend(batch["labels"].cpu().tolist())

        scores = compute_glue_metrics(args.task, all_preds, all_refs)
        primary_key = "matthews_correlation" if args.task == "cola" else "accuracy"
        if scores[primary_key] >= best_metric:
            best_metric = scores[primary_key]
            if args.mode == "lora":
                os.makedirs(args.results_dir, exist_ok=True)
                target_tag = "".join(t[0] for t in args.targets) if args.mode == "lora" else "all"
                run_id = f"{args.task}_{args.mode}_{target_tag}_r{args.r}_s{args.seed}"
                adapter_state = {
                    k: v.cpu() for k, v in model.state_dict().items()
                    if "lora_" in k or "classifier" in k
                }
                torch.save(adapter_state, os.path.join(args.results_dir, f"{run_id}_adapter.pt"))

        history.append({"epoch": epoch, "loss": total_loss / len(train_loader), "time_sec": round(epoch_time, 2), **scores})
        print(f"[{args.mode} r={args.r} seed={args.seed}] Epoch {epoch}/{args.epochs} | {scores} | {epoch_time:.1f}s")

    os.makedirs(args.results_dir, exist_ok=True)
    target_tag = "".join(t[0] for t in args.targets) if args.mode == "lora" else "all"
    run_id = f"{args.task}_{args.mode}_{target_tag}_r{args.r}_s{args.seed}"
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    summary = {
        "run_id": run_id,
        "task": args.task,
        "mode": args.mode,
        "r": args.r if args.mode == "lora" else None,
        "alpha": args.alpha if args.mode == "lora" else None,
        "targets": args.targets if args.mode == "lora" else "all",
        "lora_params": lora_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_score": best_metric,
        "history": history,
    }
    with open(os.path.join(args.results_dir, f"{run_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()