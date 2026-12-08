from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gradio as gr
from PIL import Image

from src.evaluation_metrics import MetricsEngine
from src.xai_core import (
    MODEL_SPECS,
    XAIExplainer,
    get_device,
    load_model,
    overlay_heatmap,
    preprocess_image,
)

_CACHE = {}


def get_pipeline(model_name: str, patch_size: int, steps: int):
    key = (model_name, patch_size, steps)
    if key not in _CACHE:
        device = get_device()
        model = load_model(model_name, pretrained=True, device=device)
        explainer = XAIExplainer(model, model_name)
        engine = MetricsEngine(model, patch_size=patch_size, steps=steps)
        _CACHE[key] = (explainer, engine)
    return _CACHE[key]


def plot_curves(del_curve: np.ndarray, ins_curve: np.ndarray, title: str):
    xs = np.linspace(0, 100, len(del_curve))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(xs, del_curve, label="Deletion (thấp = tốt)", color="#d62728", lw=2)
    ax.fill_between(xs, del_curve, color="#d62728", alpha=0.12)
    ax.plot(xs, ins_curve, label="Insertion (cao = tốt)", color="#2ca02c", lw=2)
    ax.fill_between(xs, ins_curve, color="#2ca02c", alpha=0.12)
    ax.set_xlabel("% Pixel quan trọng nhất được che / chèn")
    ax.set_ylabel("Xác suất lớp mục tiêu")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def run_single(
    image: Image.Image,
    model_name: str,
    method: str,
    patch_size: int,
    steps: int,
    ig_steps: int,
    alpha: float,
):
    if image is None:
        return None, None, pd.DataFrame()
    explainer, engine = get_pipeline(model_name, int(patch_size), int(steps))
    if method not in explainer.available_methods():
        method = explainer.available_methods()[0]

    raw_img, x = preprocess_image(image, device=explainer.device)
    out = explainer.explain(x, method=method, ig_steps=int(ig_steps))
    faith = engine.evaluate_faithfulness(x, out["heatmap"], target=out["target"])
    props = engine.evaluate_map_properties(out["heatmap"])

    vis = overlay_heatmap(raw_img, out["heatmap"], alpha=alpha)
    fig = plot_curves(
        faith["del_curve"],
        faith["ins_curve"],
        f"{model_name} | {method} (Class {out['target']}, p0={faith['p0']:.3f})",
    )
    df = pd.DataFrame(
        [
            {
                "Phương pháp": method,
                "Class ID": out["target"],
                "p0": faith["p0"],
                "Deletion AUC ↓": faith["del_auc"],
                "Insertion AUC ↑": faith["ins_auc"],
                "Ins - Del ↑": faith["di_gap"],
                "Độ nhiễu (tv_norm)": props["tv_norm"],
                "Thời gian (ms)": out["latency_ms"],
            }
        ]
    )
    return vis, fig, df


def run_compare(
    image: Image.Image,
    model_name: str,
    patch_size: int,
    steps: int,
    ig_steps: int,
    alpha: float,
):
    if image is None:
        return [], pd.DataFrame()
    explainer, engine = get_pipeline(model_name, int(patch_size), int(steps))
    raw_img, x = preprocess_image(image, device=explainer.device)

    methods_to_run = [m for m in explainer.available_methods() if m != "random"][:4]
    gallery = []
    rows = []
    for m in methods_to_run:
        out = explainer.explain(x, method=m, ig_steps=int(ig_steps))
        faith = engine.evaluate_faithfulness(x, out["heatmap"], target=out["target"])
        vis = overlay_heatmap(raw_img, out["heatmap"], alpha=alpha)
        gallery.append((vis, f"{m} (Ins-Del: {faith['di_gap']:+.3f})"))
        rows.append(
            {
                "Phương pháp": m,
                "Deletion AUC ↓": faith["del_auc"],
                "Insertion AUC ↑": faith["ins_auc"],
                "Ins - Del ↑": faith["di_gap"],
                "Thời gian (ms)": out["latency_ms"],
            }
        )
    df = pd.DataFrame(rows).sort_values("Ins - Del ↑", ascending=False)
    return gallery, df


with gr.Blocks(title="Đề tài 4 — XAI cho Computer Vision") as demo:
    gr.Markdown("# Demo Giải thích Mô hình Computer Vision (CNN & Vision Transformer)")
    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="pil", label="Ảnh đầu vào")
            inp_model = gr.Dropdown(
                choices=list(MODEL_SPECS.keys()), value="resnet50", label="Kiến trúc mô hình"
            )
            inp_method = gr.Dropdown(
                choices=XAIExplainer.CNN_METHODS + ["attn_rollout", "attn_grad"],
                value="gradcam",
                label="Phương pháp XAI (Tab 1)",
            )
            inp_patch = gr.Radio([8, 16, 32], value=32, label="Kích thước Patch (Pixel-Flipping)")
            inp_steps = gr.Slider(20, 100, value=50, step=10, label="Số bước đường cong (S)")
            inp_ig_steps = gr.Slider(32, 256, value=128, step=32, label="IG n_steps")
            inp_alpha = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Độ phủ Heatmap")

        with gr.Column(scale=2):
            with gr.Tab("1. Một phương pháp"):
                btn_single = gr.Button("Phân tích", variant="primary")
                with gr.Row():
                    out_vis = gr.Image(label="Heatmap Overlay")
                    out_plot = gr.Plot(label="Đường cong Deletion / Insertion")
                out_table = gr.Dataframe(label="Chỉ số định lượng")

            with gr.Tab("2. So sánh đa phương pháp"):
                btn_cmp = gr.Button("So sánh song song", variant="primary")
                out_gallery = gr.Gallery(label="So sánh trực quan", columns=2)
                out_cmp_table = gr.Dataframe(label="Bảng xếp hạng theo Ins - Del")

            with gr.Tab("3. Giải thích chỉ số"):
                gr.Markdown(
                    """
                    * **Deletion AUC (↓ càng thấp càng tốt):** Che dần các vùng quan trọng nhất; xác suất giảm càng nhanh chứng tỏ heatmap tìm đúng vùng mô hình dựa vào.
                    * **Insertion AUC (↑ càng cao càng tốt):** Bắt đầu từ ảnh mờ và khôi phục dần các vùng quan trọng nhất; xác suất tăng càng sớm chứng tỏ bằng chứng đủ mạnh.
                    * **Lưu ý ViT vs CNN:** Trên `vit_b_16`, `gradcam` bị sụp đổ khi độ tự tin cao; hãy dùng `attn_grad` hoặc `ig` để thay thế.
                    """
                )

    btn_single.click(
        run_single,
        [inp_img, inp_model, inp_method, inp_patch, inp_steps, inp_ig_steps, inp_alpha],
        [out_vis, out_plot, out_table],
    )
    btn_cmp.click(
        run_compare,
        [inp_img, inp_model, inp_patch, inp_steps, inp_ig_steps, inp_alpha],
        [out_gallery, out_cmp_table],
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo.launch(share=args.share)