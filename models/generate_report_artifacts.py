import glob
import json
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/fall2022/ghw8073/681/LoraReplication/results"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
})


def validate_all():
    jsons = sorted(
        p for p in glob.glob(os.path.join(RES_DIR, "*.json"))
        if not p.endswith("svd_subspace_analysis.json")
    )
    pts = sorted(glob.glob(os.path.join(RES_DIR, "*.pt")))

    assert len(jsons) == 28, f"Expected 28 JSONs, got {len(jsons)}"
    runs = {}
    for p in jsons:
        d = json.load(open(p))
        assert len(d.get("history", [])) > 0, f"Empty history in {p}"
        assert d.get("peak_vram_mb", 0) > 0, f"Missing VRAM in {p}"
        runs[d["run_id"]] = d

    for pt in pts:
        sd = torch.load(pt, map_location="cpu", weights_only=True)
        has_nan = any(torch.isnan(t).any().item() or torch.isinf(t).any().item() for t in sd.values())
        b_norm = sum(t.float().norm().item() for k, t in sd.items() if "lora_B" in k)
        assert not has_nan and b_norm > 0, f"Corrupt adapter: {pt}"

    print(f"ALL CHECKS PASSED: {len(jsons)} training JSONs + {len(pts)} valid .pt checkpoints.\n")
    return runs


def get_score(d):
    if d.get("best_score") is not None:
        return float(d["best_score"])
    for key in ("bleu", "nist", "meteor", "rouge_l", "cider"):
        vals = [e[key] for e in d["history"] if key in e]
        if vals:
            return float(max(vals))
    return 0.0


def fmt_pct(x):
    return f"{x * 100:.2f}%" if x <= 1.0 else f"{x:.2f}%"


def main():
    runs = validate_all()

    mrpc_lora_scores = [get_score(runs[f"mrpc_lora_qv_r8_s{s}"]) for s in (42, 43, 44)]
    cola_lora_scores = [get_score(runs[f"cola_lora_qv_r8_s{s}"]) for s in (42, 43, 44)]

    md_lines = [
        "# LoRA Replication — Aggregated Experimental Tables\n",
        "## 1. GLUE Benchmark (RoBERTa-Large, 355M)\n",
        "| Run ID | Task | Mode | Targets | Rank ($r$) | Trainable Params | Peak VRAM (MB) | Best Score |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]

    glue_order = [
        "mnli_full_ft_all_r8_s42", "mnli_lora_qv_r2_s42", "mnli_lora_qv_r8_s42", "mnli_lora_qv_r64_s42",
        "mrpc_full_ft_all_r8_s42", "mrpc_lora_qv_r8_s42", "mrpc_lora_qv_r8_s43", "mrpc_lora_qv_r8_s44",
        "cola_full_ft_all_r8_s42", "cola_lora_qv_r8_s42", "cola_lora_qv_r8_s43", "cola_lora_qv_r8_s44",
        "sst2_full_ft_all_r8_s42", "sst2_lora_qv_r1_s42", "sst2_lora_qv_r2_s42", "sst2_lora_qv_r8_s42",
        "sst2_lora_q_r16_s42", "sst2_lora_v_r16_s42", "sst2_lora_qkvd_r4_s42",
    ]
    for rid in glue_order:
        d = runs[rid]
        r_str = "-" if d["mode"] == "full_ft" else str(d["r"])
        tgt = d["targets"] if isinstance(d["targets"], str) else ",".join(d["targets"])
        sc = get_score(d)
        sc_str = f"{sc:.4f}" if d["task"] == "cola" else fmt_pct(sc)
        md_lines.append(
            f"| `{rid}` | {d['task'].upper()} | {d['mode']} | `{tgt}` | {r_str} | {d['trainable_params']:,} | {d['peak_vram_mb']:.1f} | **{sc_str}** |"
        )

    md_lines.append(
        f"\n*3-Seed LoRA Means ($r=8$, seeds 42/43/44):* **MRPC** = `{np.mean(mrpc_lora_scores)*100:.2f}% ± {np.std(mrpc_lora_scores)*100:.2f}%`, "
        f"**CoLA** = `{np.mean(cola_lora_scores):.4f} ± {np.std(cola_lora_scores):.4f}`.\n"
    )

    md_lines += [
        "## 2. E2E NLG Challenge (GPT-2 Medium & Large)\n",
        "| Run ID | Model | Mode | Rank ($r$) | Trainable Params | Peak VRAM (MB) | Best Score |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    e2e_order = [
        "e2e_gpt2-medium_full_ft_all_r4_s42", "e2e_gpt2-medium_lora_c_attn_r4_s42",
        "e2e_gpt2-large_full_ft_all_r4_s42", "e2e_gpt2-large_lora_c_attn_r4_s42",
    ]
    for rid in e2e_order:
        d = runs[rid]
        model_name = "GPT-2 Medium (355M)" if "medium" in rid else "GPT-2 Large (774M)"
        r_str = "-" if d["mode"] == "full_ft" else str(d["r"])
        md_lines.append(
            f"| `{rid}` | {model_name} | {d['mode']} | {r_str} | {d['trainable_params']:,} | {d['peak_vram_mb']:.1f} | **{get_score(d):.2f}** |"
        )

    md_lines += [
        "\n## 3. Modern Architecture Scaling & Target Ablation (Qwen2.5-3B on GSM8K)\n",
        "| Run ID | Mode | Target Modules | Rank ($r$) | Trainable Params (% Total) | Peak VRAM (MB) | GSM8K Acc. |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    qwen_order = [
        "qwen2.5-3b_full_ft_all_r8_s42",
        "qwen2.5-3b_lora_qv_r16_s42",
        "qwen2.5-3b_lora_qkvogateupdown_r4_s42",
        "qwen2.5-3b_lora_qkvogateupdown_r8_s42",
        "qwen2.5-3b_lora_qkvogateupdown_r32_s42",
    ]
    for rid in qwen_order:
        d = runs[rid]
        r_str = "-" if d["mode"] == "full_ft" else str(d["r"])
        tgt = d["targets"] if isinstance(d["targets"], str) else ",".join(d["targets"])
        pct_p = 100.0 * d["trainable_params"] / d["total_params"]
        md_lines.append(
            f"| `{rid}` | {d['mode']} | `{tgt}` | {r_str} | {d['trainable_params']:,} ({pct_p:.2f}%) | {d['peak_vram_mb']:.1f} | **{fmt_pct(get_score(d))}** |"
        )

    out_md = os.path.join(RES_DIR, "report_summary.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    # --- Plot 1: Rank Saturation Curves with Standardized 10-Point Y-Axes ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)

    panels = [
        (
            axes[0],
            [2, 8, 64],
            [get_score(runs[f"mnli_lora_qv_r{r}_s42"]) * 100 for r in (2, 8, 64)],
            get_score(runs["mnli_full_ft_all_r8_s42"]) * 100,
            "#1f77b4",
            "LoRA (q, v)",
            "MNLI (RoBERTa-Large)",
            "Validation Accuracy (%)",
            (85.0, 95.0),
        ),
        (
            axes[1],
            [1, 2, 8],
            [get_score(runs[f"sst2_lora_qv_r{r}_s42"]) * 100 for r in (1, 2, 8)],
            get_score(runs["sst2_full_ft_all_r8_s42"]) * 100,
            "#2ca02c",
            "LoRA (q, v)",
            "SST-2 (RoBERTa-Large)",
            "Validation Accuracy (%)",
            (90.0, 100.0),
        ),
        (
            axes[2],
            [4, 8, 32],
            [get_score(runs[f"qwen2.5-3b_lora_qkvogateupdown_r{r}_s42"]) for r in (4, 8, 32)],
            get_score(runs["qwen2.5-3b_full_ft_all_r8_s42"]),
            "#9467bd",
            "LoRA (All-Linear)",
            "GSM8K (Qwen2.5-3B)",
            "Test Accuracy (%)",
            (60.0, 70.0),
        ),
    ]

    for ax, rs, vals, ft_val, color, label, title, ylabel, ylim in panels:
        ax.plot(rs, vals, marker="o", markersize=8, linewidth=2.5, color=color, label=label)
        ax.axhline(ft_val, linestyle="--", linewidth=2, color="#d62728", label=f"Full FT ({ft_val:.2f}%)")
        for r, v in zip(rs, vals):
            offset_y = -15 if (title.startswith("SST-2") and r == 2) or (title.startswith("MNLI")) else 9
            ax.annotate(f"{v:.2f}%", xy=(r, v), xytext=(0, offset_y),
                        textcoords="offset points", ha="center", fontsize=10, fontweight="bold", color=color)
        ax.set_xscale("log", base=2)
        ax.set_xticks(rs)
        ax.set_xticklabels([str(r) for r in rs])
        ax.set_xlim(rs[0] * 0.72, rs[-1] * 1.38)
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(ylim[0], ylim[1] + 0.1, 2.0))
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Rank r")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "figure_rank_ablation.png"))

    # --- Plot 2: Peak VRAM Scaling Across Architectures ---
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    labels = [
        "RoBERTa-Large\n(MNLI, 355M)",
        "GPT-2 Medium\n(E2E, 355M)",
        "GPT-2 Large\n(E2E, 774M)",
        "Qwen2.5-3B\n(GSM8K, 3.09B)",
    ]
    ft_vram = [
        runs["mnli_full_ft_all_r8_s42"]["peak_vram_mb"] / 1024.0,
        runs["e2e_gpt2-medium_full_ft_all_r4_s42"]["peak_vram_mb"] / 1024.0,
        runs["e2e_gpt2-large_full_ft_all_r4_s42"]["peak_vram_mb"] / 1024.0,
        runs["qwen2.5-3b_full_ft_all_r8_s42"]["peak_vram_mb"] / 1024.0,
    ]
    lora_vram = [
        runs["mnli_lora_qv_r8_s42"]["peak_vram_mb"] / 1024.0,
        runs["e2e_gpt2-medium_lora_c_attn_r4_s42"]["peak_vram_mb"] / 1024.0,
        runs["e2e_gpt2-large_lora_c_attn_r4_s42"]["peak_vram_mb"] / 1024.0,
        runs["qwen2.5-3b_lora_qkvogateupdown_r8_s42"]["peak_vram_mb"] / 1024.0,
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, ft_vram, width=w, label="Full Fine-Tuning", color="#d62728")
    b2 = ax.bar(x + w / 2, lora_vram, width=w, label="LoRA", color="#1f77b4")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f} GB", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10.5, fontweight="bold")

    ax.set_ylabel("Peak GPU VRAM (GB)")
    ax.set_title("Peak Memory Footprint: Full Fine-Tuning vs. LoRA Across Model Scales", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 14.0)
    ax.set_yticks(np.arange(0, 14.1, 2.0))
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "figure_vram_scaling.png"))
    print("Regenerated figures with wider 10-point scales and larger typography.")


if __name__ == "__main__":
    main()