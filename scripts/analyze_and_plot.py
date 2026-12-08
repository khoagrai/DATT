from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

from src.xai_core import overlay_heatmap

plt.rcParams["axes.unicode_minus"] = False


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Hiệu chỉnh p-value đa kiểm định theo phương pháp Holm-Bonferroni."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        prev_max = max(prev_max, val)
        adjusted[orig_idx] = prev_max
    return adjusted


def load_all_runs(exp_dir: Path) -> pd.DataFrame:
    """Đọc và hợp nhất tất cả metrics.csv từ các thư mục con trong experiments/."""
    csv_files = sorted(exp_dir.glob("*/metrics.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy metrics.csv nào trong {exp_dir}. Hãy chạy run_experiment.py trước."
        )
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        df["run_dir"] = str(f.parent)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    # Nếu chạy nhiều lần trên cùng (model, image_id, method), giữ bản ghi mới nhất
    merged = merged.drop_duplicates(subset=["model", "image_id", "method"], keep="last")
    return merged


def detect_prerequisite_jsons(
    exp_dir: Path, e54_path: Optional[str], e55_path: Optional[str]
) -> Tuple[Optional[dict], Optional[dict]]:
    """Tự động nhận diện JSON của E5.4 (Hội tụ IG) và E5.5 (Sanity Check)."""
    e54_data, e55_data = None, None
    candidates = []
    if e54_path:
        candidates.append(Path(e54_path))
    if e55_path:
        candidates.append(Path(e55_path))
    candidates.extend(sorted(exp_dir.glob("*.json")))

    for p in candidates:
        if not p.exists():
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        # Nhận diện schema E5.4: có khóa baseline 'zero' hoặc 'black'
        if e54_data is None and ("zero" in data or "black" in data):
            e54_data = data
        # Nhận diện schema E5.5: giá trị bên trong chứa 'L0_orig'
        elif e55_data is None and any(
            isinstance(v, dict) and "L0_orig" in v for v in data.values()
        ):
            e55_data = data

    return e54_data, e55_data


# ==============================================================================
# 1. BẢNG SO SÁNH ĐỊNH LƯỢNG & KIỂM ĐỊNH THỐNG KÊ (TABLE 1)
# ==============================================================================
def build_quantitative_table(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for model_name, m_df in df.groupby("model"):
        rand_df = m_df[m_df["method"] == "random"].set_index("image_id")
        temp_rows = []

        for method, grp in m_df.groupby("method"):
            n = len(grp)
            row = {
                "Model": model_name,
                "Method": method,
                "N": n,
                "Del_AUC_Mean": grp["del_auc"].mean(),
                "Del_AUC_Std": grp["del_auc"].std(),
                "Ins_AUC_Mean": grp["ins_auc"].mean(),
                "Ins_AUC_Std": grp["ins_auc"].std(),
                "DI_Gap_Mean": grp["di_gap"].mean(),
                "Latency_ms": grp["latency_ms"].mean(),
                "TV_Norm": grp["tv_norm"].mean(),
                "Top10_Mass": grp["top10_mass"].mean(),
                "Blk16_R2": grp["blk16_r2"].mean(),
                "Delta_Del": 0.0,
                "Delta_Ins": 0.0,
                "Win_Rate_Del_%": np.nan,
                "Win_Rate_Ins_%": np.nan,
                "p_val_Del": np.nan,
                "p_val_Ins": np.nan,
            }
            if method != "random" and not rand_df.empty:
                aligned = grp.set_index("image_id").join(
                    rand_df[["del_auc", "ins_auc"]], rsuffix="_rand", how="inner"
                )
                if len(aligned) >= 5:
                    d_del = aligned["del_auc"] - aligned["del_auc_rand"]
                    d_ins = aligned["ins_auc"] - aligned["ins_auc_rand"]
                    row["Delta_Del"] = float(d_del.mean())
                    row["Delta_Ins"] = float(d_ins.mean())
                    row["Win_Rate_Del_%"] = float((d_del < 0).mean() * 100.0)
                    row["Win_Rate_Ins_%"] = float((d_ins > 0).mean() * 100.0)
                    try:
                        row["p_val_Del"] = float(wilcoxon(d_del).pvalue)
                    except ValueError:
                        row["p_val_Del"] = 1.0
                    try:
                        row["p_val_Ins"] = float(wilcoxon(d_ins).pvalue)
                    except ValueError:
                        row["p_val_Ins"] = 1.0
            temp_rows.append(row)

        sub_df = pd.DataFrame(temp_rows)
        valid_mask = sub_df["p_val_Ins"].notna()
        if valid_mask.any():
            sub_df.loc[valid_mask, "p_Holm_Del"] = holm_bonferroni(
                sub_df.loc[valid_mask, "p_val_Del"].tolist()
            )
            sub_df.loc[valid_mask, "p_Holm_Ins"] = holm_bonferroni(
                sub_df.loc[valid_mask, "p_val_Ins"].tolist()
            )
        rows.append(sub_df)

    res_df = pd.concat(rows, ignore_index=True).sort_values(
        by=["Model", "DI_Gap_Mean"], ascending=[True, False]
    )
    res_df.to_csv(out_dir / "table1_quantitative_comparison.csv", index=False)

    # Xuất thêm bản Markdown đẹp để dán thẳng vào báo cáo
    md_df = res_df.copy()
    md_df["Deletion ↓"] = md_df.apply(
        lambda r: f"{r['Del_AUC_Mean']:.4f} ± {r['Del_AUC_Std']:.4f}", axis=1
    )
    md_df["Insertion ↑"] = md_df.apply(
        lambda r: f"{r['Ins_AUC_Mean']:.4f} ± {r['Ins_AUC_Std']:.4f}", axis=1
    )
    md_df["ΔIns vs Rand"] = md_df["Delta_Ins"].map(lambda v: f"{v:+.4f}")
    md_df["Win Ins (%)"] = md_df["Win_Rate_Ins_%"].map(
        lambda v: "-" if pd.isna(v) else f"{v:.1f}%"
    )
    md_df["Time (ms)"] = md_df["Latency_ms"].map(lambda v: f"{v:.1f}")
    cols = ["Model", "Method", "N", "Deletion ↓", "Insertion ↑", "ΔIns vs Rand", "Win Ins (%)", "Time (ms)"]
    with open(out_dir / "table1_summary.md", "w", encoding="utf-8") as f:
        f.write("# Bảng tổng hợp kết quả định lượng XAI\n\n")
        f.write(md_df[cols].to_markdown(index=False))
        f.write("\n")

    return res_df


# ==============================================================================
# 2. BIỂU ĐỒ ĐƯỜNG CONG DELETION / INSERTION TRUNG BÌNH (FIG 1)
# ==============================================================================
def plot_faithfulness_curves(df: pd.DataFrame, out_dir: Path):
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(
        nrows=len(models), ncols=2, figsize=(13, 4.6 * len(models)), squeeze=False
    )

    for r_idx, model_name in enumerate(models):
        m_df = df[df["model"] == model_name]
        ax_del, ax_ins = axes[r_idx, 0], axes[r_idx, 1]

        for method, grp in m_df.groupby("method"):
            del_list, ins_list = [], []
            for _, row in grp.iterrows():
                npz_path = Path(row["run_dir"]) / "curves" / f"{row['image_id']}__{method}.npz"
                if npz_path.exists():
                    data = np.load(npz_path)
                    del_list.append(data["del_curve"])
                    ins_list.append(data["ins_curve"])
            if not del_list:
                continue

            del_arr = np.vstack(del_list)
            ins_arr = np.vstack(ins_list)
            xs = np.linspace(0, 100, del_arr.shape[1])

            style = "--" if method == "random" else "-"
            lw = 2.2 if method in ("gradcam", "attn_grad", "ig") else 1.5

            ax_del.plot(xs, del_arr.mean(axis=0), linestyle=style, lw=lw, label=method)
            ax_ins.plot(xs, ins_arr.mean(axis=0), linestyle=style, lw=lw, label=method)

        ax_del.set_title(f"{model_name} — Deletion Curve (Thấp hơn = Tốt hơn ↓)", fontweight="bold")
        ax_del.set_xlabel("% Pixel quan trọng nhất bị che")
        ax_del.set_ylabel("Xác suất lớp mục tiêu")
        ax_del.grid(True, alpha=0.3)
        ax_del.legend(fontsize=8.5)

        ax_ins.set_title(f"{model_name} — Insertion Curve (Cao hơn = Tốt hơn ↑)", fontweight="bold")
        ax_ins.set_xlabel("% Pixel quan trọng nhất được khôi phục")
        ax_ins.set_ylabel("Xác suất lớp mục tiêu")
        ax_ins.grid(True, alpha=0.3)
        ax_ins.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_faithfulness_curves.png", dpi=200)
    plt.close(fig)


# ==============================================================================
# 3. BIỂU ĐỒ HỘI TỤ INTEGRATED GRADIENTS E5.4 (FIG 2)
# ==============================================================================
def plot_e54_convergence(e54_data: Optional[dict], out_dir: Path):
    if not e54_data:
        print("[Bỏ qua Fig 2] Chưa tìm thấy file JSON kết quả E5.4.")
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for b_name, step_dict in e54_data.items():
        steps = sorted(int(k) for k in step_dict.keys())
        deltas = [step_dict[str(s)]["mean_abs_delta"] for s in steps]
        ax.plot(steps, deltas, marker="o", lw=2, label=f"Baseline: {b_name}")

    ax.axhline(0.1, color="#d62728", linestyle="--", lw=1.5, label="Ngưỡng hội tụ |Δ| = 0.1")
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256, 512])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Số bước tích phân (n_steps)")
    ax.set_ylabel("Trung bình |Convergence Delta| ↓")
    ax.set_title("E5.4 — Kiểm định hội tụ Integrated Gradients (Tiên đề Completeness)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_ig_convergence.png", dpi=200)
    plt.close(fig)


# ==============================================================================
# 4. BIỂU ĐỒ SANITY CHECK ADEBAYO E5.5 (FIG 3)
# ==============================================================================
def plot_e55_sanity_check(e55_data: Optional[dict], out_dir: Path):
    if not e55_data:
        print("[Bỏ qua Fig 3] Chưa tìm thấy file JSON kết quả E5.5.")
        return

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for method, stage_dict in e55_data.items():
        stages = list(stage_dict.keys())
        rhos = [stage_dict[s] for s in stages]
        ax.plot(stages, rhos, marker="s", lw=2, label=method)

    ax.axhline(0.3, color="#d62728", linestyle="--", lw=1.5, label="Ngưỡng Edge-Detector (ρ = 0.3)")
    ax.set_xlabel("Mức độ ngẫu nhiên hóa trọng số (từ đỉnh xuống đáy mạng)")
    ax.set_ylabel("Tương quan hạng Spearman (ρ) với Heatmap gốc")
    ax.set_title("E5.5 — Cascading Model-Parameter Randomization (Adebayo Sanity Check)", fontweight="bold")
    ax.set_ylim(-0.1, 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_adebayo_sanity_check.png", dpi=200)
    plt.close(fig)


# ==============================================================================
# 5. NGHỊCH LÝ ĐỘ TIN CẬY CNN VS. VIT (FIG 4)
# ==============================================================================
def plot_confidence_paradox(df: pd.DataFrame, out_dir: Path):
    bins = [0.0, 0.3, 0.6, 0.9, 1.01]
    labels = ["p < 0.3", "0.3 - 0.6", "0.6 - 0.9", "p > 0.9"]
    df = df.copy()
    df["conf_bin"] = pd.cut(df["p0"], bins=bins, labels=labels, right=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    has_line = False

    for model_name, m_df in df.groupby("model"):
        rand_map = m_df[m_df["method"] == "random"].set_index("image_id")["ins_auc"]
        if rand_map.empty:
            continue
        target_methods = [m for m in ["gradcam", "attn_grad", "ig"] if m in m_df["method"].unique()]
        for method in target_methods:
            sub = m_df[m_df["method"] == method].copy()
            sub["delta_ins"] = sub["ins_auc"] - sub["image_id"].map(rand_map)
            grouped = sub.groupby("conf_bin", observed=False)["delta_ins"].mean()
            ax.plot(labels, grouped.values, marker="o", lw=2, label=f"{model_name} · {method}")
            has_line = True

    if not has_line:
        plt.close(fig)
        return

    ax.axhline(0.0, color="black", linestyle=":", lw=1.2, label="Mốc Random (ΔIns = 0)")
    ax.set_xlabel("Khoảng xác suất dự đoán (p0)")
    ax.set_ylabel("Δ Insertion AUC so với Random (↑ tốt hơn)")
    ax.set_title("H7 — Nghịch lý độ tin cậy giữa kiến trúc CNN và ViT", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_confidence_paradox.png", dpi=200)
    plt.close(fig)


# ==============================================================================
# 6. TRÍCH XUẤT TỰ ĐỘNG 3 NHÓM CASE STUDY LỖI SAI (FIG 5)
# ==============================================================================
def extract_and_plot_error_cases(df: pd.DataFrame, data_dir: Path, out_dir: Path):
    img_lookup = {
        p.stem: p
        for p in data_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    cases = []

    # Nhóm 1: Ảnh mà Grad-CAM trên CNN thua Random ở Insertion (Per-image failure)
    cnn_models = [m for m in df["model"].unique() if "vit" not in m]
    if cnn_models:
        m_df = df[df["model"] == cnn_models[0]]
        piv = m_df.pivot(index="image_id", columns="method", values="ins_auc")
        if "gradcam" in piv.columns and "random" in piv.columns:
            piv["delta"] = piv["gradcam"] - piv["random"]
            worst_id = str(piv["delta"].idxmin())
            alt_m = "ig" if "ig" in piv.columns else "saliency"
            cases.append(
                {
                    "group": "Nhóm 1: Thất bại cá thể trên CNN",
                    "model": cnn_models[0],
                    "image_id": worst_id,
                    "m1": "gradcam",
                    "m2": alt_m,
                    "note": f"Grad-CAM ΔIns={piv.loc[worst_id, 'delta']:+.3f} (thua Random)",
                }
            )

    # Nhóm 2: Nghịch lý độ tin cậy trên ViT (p0 cao nhưng Grad-CAM sụp đổ vs Attn×Grad)
    vit_models = [m for m in df["model"].unique() if "vit" in m]
    if vit_models:
        v_df = df[df["model"] == vit_models[0]]
        piv_v = v_df.pivot(index="image_id", columns="method", values="ins_auc")
        p0_map = v_df.groupby("image_id")["p0"].first()
        if "gradcam" in piv_v.columns and "random" in piv_v.columns:
            piv_v["delta"] = piv_v["gradcam"] - piv_v["random"]
            high_conf = piv_v[p0_map >= 0.7]
            target_pool = high_conf if not high_conf.empty else piv_v
            worst_vit_id = str(target_pool["delta"].idxmin())
            alt_v = "attn_grad" if "attn_grad" in piv_v.columns else "ig"
            cases.append(
                {
                    "group": "Nhóm 2: Nghịch lý tin cậy trên ViT",
                    "model": vit_models[0],
                    "image_id": worst_vit_id,
                    "m1": "gradcam",
                    "m2": alt_v,
                    "note": f"p0={p0_map[worst_vit_id]:.2f}, Grad-CAM ΔIns={piv_v.loc[worst_vit_id, 'delta']:+.3f}",
                }
            )

    # Nhóm 3: Độ tin cậy thấp / phân tán đặc trưng (p0 thấp nhất)
    low_row = df.sort_values("p0", ascending=True).iloc[0]
    m_low = str(low_row["model"])
    id_low = str(low_row["image_id"])
    avail_m = df[df["model"] == m_low]["method"].unique().tolist()
    m1_low = "saliency" if "saliency" in avail_m else avail_m[0]
    m2_low = "gradcam" if "gradcam" in avail_m else avail_m[-1]
    cases.append(
        {
            "group": "Nhóm 3: Dự đoán tự tin thấp (phân tán nền)",
            "model": m_low,
            "image_id": id_low,
            "m1": m1_low,
            "m2": m2_low,
            "note": f"p0={low_row['p0']:.2f}, Class={int(low_row['target_class'])}",
        }
    )

    with open(out_dir / "error_cases_report.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    if not cases:
        return

    fig, axes = plt.subplots(nrows=len(cases), ncols=3, figsize=(12, 4.0 * len(cases)), squeeze=False)
    for idx, c in enumerate(cases):
        img_id = c["image_id"]
        raw_img = (
            Image.open(img_lookup[img_id]).convert("RGB").resize((224, 224))
            if img_id in img_lookup
            else Image.new("RGB", (224, 224), color=(128, 128, 128))
        )
        axes[idx, 0].imshow(raw_img)
        axes[idx, 0].set_title(f"{c['group']}\n{img_id} ({c['note']})", fontsize=9.5, fontweight="bold")
        axes[idx, 0].axis("off")

        for col_i, m_name in enumerate([c["m1"], c["m2"]], start=1):
            sub_r = df[(df["model"] == c["model"]) & (df["image_id"] == img_id) & (df["method"] == m_name)]
            if not sub_r.empty:
                r0 = sub_r.iloc[0]
                npz_p = Path(r0["run_dir"]) / "curves" / f"{img_id}__{m_name}.npz"
                if npz_p.exists() and "heatmap" in np.load(npz_p):
                    hm = np.load(npz_p)["heatmap"].astype(np.float32)
                    vis = overlay_heatmap(raw_img, hm, alpha=0.5)
                    axes[idx, col_i].imshow(vis)
                    axes[idx, col_i].set_title(
                        f"{c['model']} · {m_name}\nDel={r0['del_auc']:.3f} | Ins={r0['ins_auc']:.3f}",
                        fontsize=9.5,
                    )
            axes[idx, col_i].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_error_case_studies.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp số liệu & vẽ biểu đồ báo cáo")
    parser.add_argument("--exp-dir", default="experiments")
    parser.add_argument("--data-dir", default="data/val_subset")
    parser.add_argument("--e54-json", default=None)
    parser.add_argument("--e55-json", default=None)
    parser.add_argument("--out-dir", default="reports/figures")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_runs(exp_dir)
    e54_data, e55_data = detect_prerequisite_jsons(exp_dir, args.e54_json, args.e55_json)

    table_df = build_quantitative_table(df, out_dir)
    plot_faithfulness_curves(df, out_dir)
    plot_e54_convergence(e54_data, out_dir)
    plot_e55_sanity_check(e55_data, out_dir)
    plot_confidence_paradox(df, out_dir)
    extract_and_plot_error_cases(df, Path(args.data_dir), out_dir)

    print(f"Hoàn tất! Toàn bộ bảng số liệu và biểu đồ đã xuất tại: {out_dir.resolve()}")
    print(table_df[["Model", "Method", "N", "Del_AUC_Mean", "Ins_AUC_Mean", "Delta_Ins", "Win_Rate_Ins_%"]].to_string(index=False))


if __name__ == "__main__":
    main()