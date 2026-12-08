from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from src.evaluation_metrics import MetricsEngine
from src.experiment_store import ExperimentStore
from src.xai_core import XAIExplainer, get_device, load_model, preprocess_image


def main():
    parser = argparse.ArgumentParser(description="Chạy benchmark XAI thống nhất")
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--data-dir", default="data/sample_dataset")
    parser.add_argument("--run-id", default=None, help="Truyền run_id cũ để chạy tiếp (resume)")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--ig-steps", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=500)
    args = parser.parse_args()

    device = get_device()
    model = load_model(args.model, pretrained=True, device=device)
    explainer = XAIExplainer(model, args.model)
    metrics_engine = MetricsEngine(
        model, patch_size=args.patch_size, steps=args.steps
    )
    store = ExperimentStore(run_id=args.run_id)

    methods = args.methods or explainer.available_methods()
    if "random" not in methods:
        methods = ["random"] + methods

    store.save_config(vars(args))
    completed = store.get_completed_keys()

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    img_paths = sorted(
        [p for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in exts]
    )[: args.max_images]

    try:
        for img_path in tqdm(img_paths, desc=f"Benchmark {args.model}"):
            image_id = img_path.stem
            _, x = preprocess_image(Image.open(img_path), device=device)

            for m in methods:
                if (image_id, m) in completed:
                    continue

                exp_out = explainer.explain(x, method=m, ig_steps=args.ig_steps)
                hm = exp_out["heatmap"]
                target = exp_out["target"]

                faith = metrics_engine.evaluate_faithfulness(x, hm, target=target)
                props = metrics_engine.evaluate_map_properties(hm)

                row = {
                    "image_id": image_id,
                    "model": args.model,
                    "method": m,
                    "target_class": target,
                    "p0": faith["p0"],
                    "del_auc": faith["del_auc"],
                    "ins_auc": faith["ins_auc"],
                    "di_gap": faith["di_gap"],
                    "del_auc_norm": faith["del_auc_norm"],
                    "ins_auc_norm": faith["ins_auc_norm"],
                    "del_p_at10": faith["del_p_at10"],
                    "ins_p_at10": faith["ins_p_at10"],
                    "latency_ms": exp_out["latency_ms"],
                    "convergence_delta": exp_out["convergence_delta"],
                    "tv_norm": props["tv_norm"],
                    "top10_mass": props["top10_mass"],
                    "blk16_r2": props["blk16_r2"],
                }
                store.append_record(
                    row,
                    del_curve=faith["del_curve"],
                    ins_curve=faith["ins_curve"],
                    heatmap=hm,
                )
    finally:
        explainer.close()

    summary = store.summarize()
    print(f"Hoàn tất! Đã lưu kết quả tại: {store.run_dir}")
    print(f"Tổng số cặp đã xử lý: {summary.get('total_pairs', 0)}")


if __name__ == "__main__":
    main()