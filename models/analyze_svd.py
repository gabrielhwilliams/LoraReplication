import json
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForSequenceClassification

RES_DIR = "/home/fall2022/ghw8073/681/LoraReplication/results"
R8_PATH = os.path.join(RES_DIR, "mnli_lora_qv_r8_s42_adapter.pt")
R64_PATH = os.path.join(RES_DIR, "mnli_lora_qv_r64_s42_adapter.pt")
OUT_JSON = os.path.join(RES_DIR, "svd_subspace_analysis.json")
OUT_PNG = os.path.join(RES_DIR, "figure3_subspace_overlap.png")


def grassmann_similarity(U8, U64, i, j):
    sub8 = U8[:, :i]
    sub64 = U64[:, :j]
    overlap = torch.linalg.norm(sub8.T @ sub64, ord="fro").item() ** 2
    return overlap / min(i, j)


def reconstruct_delta_w(sd, prefix, alpha):
    a_key = f"{prefix}.lora_A.weight" if f"{prefix}.lora_A.weight" in sd else f"{prefix}.lora_A"
    b_key = f"{prefix}.lora_B.weight" if f"{prefix}.lora_B.weight" in sd else f"{prefix}.lora_B"
    A = sd[a_key].float()
    B = sd[b_key].float()
    r = A.shape[0]
    return (alpha / r) * (B @ A)


def main():
    sd8 = torch.load(R8_PATH, map_location="cpu", weights_only=True)
    sd64 = torch.load(R64_PATH, map_location="cpu", weights_only=True)

    # Identify all adapted layer prefixes
    prefixes = sorted({
        k.replace(".lora_A.weight", "").replace(".lora_A", "")
        for k in sd8.keys() if "lora_A" in k
    })
    print(f"Found {len(prefixes)} adapted modules in MNLI checkpoints.")

    # Load pretrained base model to compute Section 7.2 amplification factors
    base_model = AutoModelForSequenceClassification.from_pretrained(
        "FacebookAI/roberta-large", num_labels=3
    )
    base_sd = {k: v.float() for k, v in base_model.state_dict().items()}

    # Compute average Grassmann similarity matrix (i in 1..8, j in 1..64) across layers
    q_phi = np.zeros((8, 64))
    v_phi = np.zeros((8, 64))
    q_count, v_count = 0, 0
    amplifications = []

    for pref in prefixes:
        dW8 = reconstruct_delta_w(sd8, pref, alpha=16.0)
        dW64 = reconstruct_delta_w(sd64, pref, alpha=128.0)

        U8, S8, Vh8 = torch.linalg.svd(dW8, full_matrices=False)
        U64, S64, Vh64 = torch.linalg.svd(dW64, full_matrices=False)

        phi_mat = np.zeros((8, 64))
        for i in range(1, 9):
            for j in range(1, 65):
                phi_mat[i - 1, j - 1] = grassmann_similarity(U8, U64, i, j)

        if "query" in pref:
            q_phi += phi_mat
            q_count += 1
        elif "value" in pref:
            v_phi += phi_mat
            v_count += 1

        # Section 7.2 Amplification factor: ||dW||_F / ||U_top^T W0 V_top||_F
        w0_key = f"{pref}.weight" if f"{pref}.weight" in base_sd else f"{pref}.base_layer.weight"
        if w0_key in base_sd:
            W0 = base_sd[w0_key]
            U_top = U8[:, :8]
            V_top = Vh8[:8, :].T
            proj_w0 = torch.linalg.norm(U_top.T @ W0 @ V_top, ord="fro").item()
            norm_dw = torch.linalg.norm(dW8, ord="fro").item()
            amp = norm_dw / max(proj_w0, 1e-12)
            amplifications.append({
                "module": pref,
                "phi_1_1": float(phi_mat[0, 0]),
                "phi_2_2": float(phi_mat[1, 1]),
                "norm_dW": norm_dw,
                "proj_W0": proj_w0,
                "amplification_factor": amp,
            })

    q_phi /= max(q_count, 1)
    v_phi /= max(v_count, 1)

    summary = {
        "q_layers_count": q_count,
        "v_layers_count": v_count,
        "mean_phi_1_1_query": float(q_phi[0, 0]),
        "mean_phi_1_1_value": float(v_phi[0, 0]),
        "mean_phi_1_8_query": float(q_phi[0, 7]),
        "mean_phi_1_8_value": float(v_phi[0, 7]),
        "random_baseline_phi_1_1": 1.0 / 1024.0,
        "mean_amplification_factor": float(np.mean([a["amplification_factor"] for a in amplifications])),
        "per_layer": amplifications,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    # Plot Figure 3 style side-by-side heatmaps (Query vs Value, i=1..8, j=1..64)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=200)
    for ax, mat, title in [
        (axes[0], q_phi, r"Query ($W_q$) Subspace Similarity $\phi(A_{r=8}, A_{r=64}, i, j)$"),
        (axes[1], v_phi, r"Value ($W_v$) Subspace Similarity $\phi(A_{r=8}, A_{r=64}, i, j)$"),
    ]:
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=max(0.6, mat.max()))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Rank index $j$ in $A_{r=64}$ (1 to 64)")
        ax.set_ylabel("Rank index $i$ in $A_{r=8}$ (1 to 8)")
        ax.set_yticks(range(8))
        ax.set_yticklabels(range(1, 9))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"Saved {OUT_JSON} and {OUT_PNG}")
    print(f"Mean phi(1,1) Query: {summary['mean_phi_1_1_query']:.4f} | Value: {summary['mean_phi_1_1_value']:.4f} (random = {summary['random_baseline_phi_1_1']:.5f})")
    print(f"Mean Amplification Factor: {summary['mean_amplification_factor']:.2f}x")


if __name__ == "__main__":
    main()
