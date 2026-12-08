from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from captum.attr import IntegratedGradients
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

from src.xai_core import XAIExplainer, get_device, load_model, preprocess_image


def collect_images(data_dir: str, limit: int) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted([p for p in Path(data_dir).rglob("*") if p.suffix.lower() in exts])
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong thư mục: {data_dir}")
    return paths[:limit]


def run_e54_ig_convergence(
    model_name: str,
    data_dir: str,
    max_images: int = 10,
    baselines: List[str] | None = None,
    steps_list: List[int] | None = None,
    internal_batch_size: int = 16,
    out_path: str = "experiments/e54_resnet50.json",
):
    device = get_device()
    model = load_model(model_name, pretrained=True, device=device)
    ig = IntegratedGradients(model)
    paths = collect_images(data_dir, max_images)

    baselines = baselines or ["zero", "blur"]
    steps_list = steps_list or [32, 64, 128, 256]

    ckpt_path = Path(out_path).with_suffix(".ckpt.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)
    else:
        raw_records = {}

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for p in tqdm(paths, desc=f"E5.4 IG ({model_name} on {device})"):
        img_id = p.stem
        if img_id in raw_records and all(
            b in raw_records[img_id]
            and all(str(s) in raw_records[img_id][b] for s in steps_list)
            for b in baselines
        ):
            continue

        _, x = preprocess_image(Image.open(p), device=device)
        with torch.no_grad():
            target = int(model(x).argmax(dim=1).item())

        g = torch.Generator(device=device).manual_seed(42)
        all_b_tensors = {
            "zero": torch.zeros_like(x),
            "black": (0.0 - mean) / std,
            "blur": TF.gaussian_blur(x, kernel_size=[21, 21], sigma=[10.0, 10.0]),
            "gaussian": torch.randn(x.shape, generator=g, device=device) * 0.5,
        }

        raw_records.setdefault(img_id, {})
        for b_name in baselines:
            b_t = all_b_tensors[b_name]
            raw_records[img_id].setdefault(b_name, {})

            for s in steps_list:
                if str(s) in raw_records[img_id][b_name]:
                    continue
                _, delta = ig.attribute(
                    x,
                    baselines=b_t,
                    target=target,
                    n_steps=s,
                    method="gausslegendre",
                    internal_batch_size=internal_batch_size,
                    return_convergence_delta=True,
                )
                raw_records[img_id][b_name][str(s)] = round(float(delta.abs().item()), 6)
                model.zero_grad(set_to_none=True)

        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(raw_records, f, indent=2)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    report = {}
    for b_name in baselines:
        report[b_name] = {}
        for s in steps_list:
            vals = [
                raw_records[p.stem][b_name][str(s)]
                for p in paths
                if p.stem in raw_records
                and b_name in raw_records[p.stem]
                and str(s) in raw_records[p.stem][b_name]
            ]
            m_delta = float(np.mean(vals)) if vals else float("nan")
            report[b_name][str(s)] = {
                "n_images": len(vals),
                "mean_abs_delta": round(m_delta, 4),
                "pass_lt_0_1": bool(m_delta < 0.1),
            }
    return report


def _reset_weights(module: nn.Module, seed: int):
    torch.manual_seed(seed)
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def run_e55_sanity_check(
    model_name: str, data_dir: str, max_images: int = 15, ig_steps: int = 16
):
    device = get_device()
    base_model = load_model(model_name, pretrained=True, device=device)
    work_model = copy.deepcopy(base_model).to(device).eval()
    paths = collect_images(data_dir, max_images)

    samples = []
    for p in paths:
        _, x = preprocess_image(Image.open(p), device=device)
        with torch.no_grad():
            t = int(work_model(x).argmax(dim=1).item())
        samples.append((x, t))

    if model_name == "resnet50":
        stages = [
            ("L0_orig", []),
            ("L1_fc", [work_model.fc]),
            ("L2_layer4", [work_model.layer4]),
            ("L3_layer3", [work_model.layer3]),
            ("L4_layer2", [work_model.layer2]),
            ("L5_layer1_conv1", [work_model.layer1, work_model.conv1]),
        ]
        methods = ["saliency", "input_x_grad", "gradcam", "gradcam_pp", "ig"]
    elif model_name == "vit_b_16":
        layers = work_model.encoder.layers
        stages = [
            ("L0_orig", []),
            ("L1_heads", [work_model.heads]),
            ("L2_blk_9_11", [layers[9], layers[10], layers[11]]),
            ("L3_blk_6_8", [layers[6], layers[7], layers[8]]),
            ("L4_blk_3_5", [layers[3], layers[4], layers[5]]),
            ("L5_blk_0_2_proj", [layers[0], layers[1], layers[2], work_model.conv_proj]),
        ]
        methods = ["saliency", "attn_rollout", "attn_grad", "gradcam", "ig"]
    else:
        raise ValueError("Sanity check mặc định hỗ trợ resnet50 và vit_b_16.")

    orig_maps = {m: [] for m in methods}
    out_report = {m: {} for m in methods}

    for idx_stage, (stage_name, mods) in enumerate(
        tqdm(stages, desc=f"E5.5 Sanity ({model_name} on {device})")
    ):
        for mod in mods:
            _reset_weights(mod, seed=100 + idx_stage)

        explainer = XAIExplainer(work_model, model_name)
        try:
            for m in methods:
                rhos = []
                for idx_img, (x, t) in enumerate(samples):
                    hm = explainer.explain(x, method=m, target=t, ig_steps=ig_steps)["heatmap"]
                    if idx_stage == 0:
                        orig_maps[m].append(hm)
                        rhos.append(1.0)
                    else:
                        rho, _ = spearmanr(orig_maps[m][idx_img].ravel(), hm.ravel())
                        rhos.append(0.0 if np.isnan(rho) else float(rho))
                out_report[m][stage_name] = round(float(np.mean(rhos)), 4)
        finally:
            explainer.close()

    return out_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm tiên quyết E5.4 và E5.5")
    parser.add_argument("--task", choices=["e54", "e55"], required=True)
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--data-dir", default="data/val_subset")
    parser.add_argument("--max-images", type=int, default=10)
    parser.add_argument("--internal-batch-size", type=int, default=16)
    parser.add_argument("--baselines", nargs="+", default=["zero", "blur"])
    parser.add_argument("--steps", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--out", default="experiments/prerequisites_result.json")
    args = parser.parse_args()

    if args.task == "e54":
        res = run_e54_ig_convergence(
            model_name=args.model,
            data_dir=args.data_dir,
            max_images=args.max_images,
            baselines=args.baselines,
            steps_list=args.steps,
            internal_batch_size=args.internal_batch_size,
            out_path=args.out,
        )
    else:
        res = run_e55_sanity_check(
            model_name=args.model,
            data_dir=args.data_dir,
            max_images=args.max_images,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu kết quả tại: {args.out}")