from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


class ExperimentStore:
    """Quản lý lưu trữ thống nhất cho toàn bộ benchmark (giải quyết P10/E8.3)."""

    def __init__(self, base_dir: str = "experiments", run_id: str | None = None):
        if run_id is None:
            run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = Path(base_dir) / run_id
        self.curves_dir = self.run_dir / "curves"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.curves_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.run_dir / "metrics.csv"
        self.config_path = self.run_dir / "config.json"
        self.summary_path = self.run_dir / "summary.json"

    def save_config(self, config: Dict):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def get_completed_keys(self) -> Set[Tuple[str, str]]:
        if not self.csv_path.exists():
            return set()
        df = pd.read_csv(self.csv_path)
        return set(zip(df["image_id"].astype(str), df["method"].astype(str)))

    def append_record(
        self,
        row: Dict,
        del_curve: np.ndarray,
        ins_curve: np.ndarray,
        heatmap: np.ndarray | None = None,
    ):
        curve_file = self.curves_dir / f"{row['image_id']}__{row['method']}.npz"
        payload = {"del_curve": del_curve, "ins_curve": ins_curve}
        if heatmap is not None:
            payload["heatmap"] = heatmap.astype(np.float16)
        np.savez_compressed(curve_file, **payload)

        df_row = pd.DataFrame([row])
        write_header = not self.csv_path.exists()
        df_row.to_csv(self.csv_path, mode="a", header=write_header, index=False)

    def summarize(self) -> Dict:
        if not self.csv_path.exists():
            return {}
        df = pd.read_csv(self.csv_path)
        summary = {"total_pairs": int(len(df)), "methods": {}}

        rand_df = df[df["method"] == "random"].set_index("image_id")

        for method, grp in df.groupby("method"):
            entry = {
                "n": int(len(grp)),
                "del_auc_mean": round(float(grp["del_auc"].mean()), 4),
                "del_auc_std": round(float(grp["del_auc"].std()), 4),
                "ins_auc_mean": round(float(grp["ins_auc"].mean()), 4),
                "ins_auc_std": round(float(grp["ins_auc"].std()), 4),
                "latency_ms_mean": round(float(grp["latency_ms"].mean()), 2),
                "tv_norm_mean": round(float(grp["tv_norm"].mean()), 4),
                "blk16_r2_mean": round(float(grp["blk16_r2"].mean()), 4),
            }
            if method != "random" and not rand_df.empty:
                aligned = grp.set_index("image_id").join(
                    rand_df[["del_auc", "ins_auc"]], rsuffix="_rand", how="inner"
                )
                if len(aligned) >= 5:
                    d_del = aligned["del_auc"] - aligned["del_auc_rand"]
                    d_ins = aligned["ins_auc"] - aligned["ins_auc_rand"]
                    entry["delta_del_mean"] = round(float(d_del.mean()), 4)
                    entry["delta_ins_mean"] = round(float(d_ins.mean()), 4)
                    entry["win_rate_del"] = round(float((d_del < 0).mean()), 4)
                    entry["win_rate_ins"] = round(float((d_ins > 0).mean()), 4)
                    entry["wilcoxon_p_del"] = float(wilcoxon(d_del).pvalue)
                    entry["wilcoxon_p_ins"] = float(wilcoxon(d_ins).pvalue)
            summary["methods"][str(method)] = entry

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary