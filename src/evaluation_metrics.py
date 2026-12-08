from __future__ import annotations

import argparse
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from src.xai_core import IMAGENET_MEAN, IMAGENET_STD


class MetricsEngine:
    """Bộ tính toán Faithfulness (Deletion/Insertion AUC) và Map Statistics."""

    def __init__(
        self,
        model: nn.Module,
        patch_size: int = 32,
        steps: int = 50,
        del_baseline: str = "mean",
        ins_baseline: str = "blur",
        score_mode: str = "softmax",
        seed: int = 42,
        batch_size: int = 32,
    ):
        self.model = model.eval()
        first_tensor = next(model.parameters(), None)
        if first_tensor is None:
            first_tensor = next(model.buffers(), None)
        self.device = first_tensor.device if first_tensor is not None else torch.device("cpu")
        self.patch_size = patch_size
        self.steps = steps
        self.del_baseline = del_baseline
        self.ins_baseline = ins_baseline
        self.score_mode = score_mode
        self.seed = seed
        self.batch_size = batch_size

    def _build_baseline(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "mean":
            return torch.zeros_like(x)
        if mode == "black":
            mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
            return (0.0 - mean) / std
        if mode == "white":
            mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
            return (1.0 - mean) / std
        if mode == "blur":
            return TF.gaussian_blur(x, kernel_size=[11, 11], sigma=[5.0, 5.0])
        if mode == "noise":
            g = torch.Generator(device=x.device).manual_seed(self.seed)
            return torch.randn(x.shape, generator=g, device=x.device)
        raise ValueError(f"Baseline không hỗ trợ: {mode}")

    def _rank_map(self, heatmap: np.ndarray) -> torch.Tensor:
        """
        Trả về tensor (H, W) chứa thứ hạng [0 .. N-1] của từng pixel theo độ quan trọng giảm dần.
        Có phá hòa ngẫu nhiên tất định để tránh bias với heatmap dạng khối như Grad-CAM.
        """
        H, W = heatmap.shape
        rng = np.random.default_rng(self.seed)

        if self.patch_size > 1:
            gh, gw = H // self.patch_size, W // self.patch_size
            reshaped = heatmap[: gh * self.patch_size, : gw * self.patch_size].reshape(
                gh, self.patch_size, gw, self.patch_size
            )
            patch_scores = reshaped.mean(axis=(1, 3))
            tie_breaker = rng.uniform(0, 1e-7, size=patch_scores.shape)
            order = np.argsort(-(patch_scores + tie_breaker).ravel())
            patch_ranks = np.empty_like(order)
            patch_ranks[order] = np.arange(len(order))
            patch_ranks = patch_ranks.reshape(gh, gw)
            pixel_ranks = np.repeat(
                np.repeat(patch_ranks, self.patch_size, axis=0), self.patch_size, axis=1
            )
            total_units = gh * gw
        else:
            tie_breaker = rng.uniform(0, 1e-7, size=heatmap.shape)
            order = np.argsort(-(heatmap + tie_breaker).ravel())
            pixel_ranks = np.empty_like(order)
            pixel_ranks[order] = np.arange(len(order))
            pixel_ranks = pixel_ranks.reshape(H, W)
            total_units = H * W

        return torch.from_numpy(pixel_ranks).to(self.device), total_units

    @torch.no_grad()
    def _score_batch(self, batch_x: torch.Tensor, target: int) -> np.ndarray:
        scores = []
        for start in range(0, batch_x.size(0), self.batch_size):
            chunk = batch_x[start : start + self.batch_size]
            logits = self.model(chunk)
            if self.score_mode == "softmax":
                s = torch.softmax(logits, dim=1)[:, target]
            elif self.score_mode == "logit":
                s = logits[:, target]
            else:
                raise ValueError(f"score_mode không hợp lệ: {self.score_mode}")
            scores.append(s.cpu().numpy())
        return np.concatenate(scores, axis=0)

    @torch.no_grad()
    def evaluate_faithfulness(
        self, x: torch.Tensor, heatmap: np.ndarray, target: int
    ) -> Dict[str, object]:
        x = x.to(self.device)
        rank_map, total_units = self._rank_map(heatmap)
        ks = np.round(np.linspace(0, total_units, self.steps + 1)).astype(int)

        # Mask (S+1, 1, H, W): True tại các pixel thuộc top-k quan trọng nhất
        masks = torch.stack([(rank_map < int(k)) for k in ks], dim=0).unsqueeze(1).float()

        b_del = self._build_baseline(x, self.del_baseline)
        b_ins = self._build_baseline(x, self.ins_baseline)

        del_imgs = x * (1.0 - masks) + b_del * masks
        ins_imgs = b_ins * (1.0 - masks) + x * masks

        del_curve = self._score_batch(del_imgs, target)
        ins_curve = self._score_batch(ins_imgs, target)

        xs = np.linspace(0.0, 1.0, self.steps + 1)
        del_auc = float(np.trapezoid(del_curve, xs))
        ins_auc = float(np.trapezoid(ins_curve, xs))
        p0 = float(del_curve[0])
        idx_10 = max(1, int(round(0.1 * self.steps)))

        return {
            "p0": round(p0, 6),
            "del_auc": round(del_auc, 6),
            "ins_auc": round(ins_auc, 6),
            "di_gap": round(ins_auc - del_auc, 6),
            "del_auc_norm": round(del_auc / (p0 + 1e-8), 6),
            "ins_auc_norm": round(ins_auc / (p0 + 1e-8), 6),
            "del_p_at10": round(float(del_curve[idx_10]), 6),
            "ins_p_at10": round(float(ins_curve[idx_10]), 6),
            "del_curve": del_curve.astype(np.float32),
            "ins_curve": ins_curve.astype(np.float32),
        }

    @staticmethod
    def evaluate_map_properties(
        heatmap: np.ndarray, object_mask: Optional[np.ndarray] = None
    ) -> Dict[str, Optional[float]]:
        """Tính tv_norm (độ nhiễu), top10_mass (độ tập trung), blk16_r2 (độ thô), loc_gain."""
        h = np.asarray(heatmap, dtype=np.float32)
        mean_val = float(h.mean()) + 1e-8

        # 1. Total Variation chuẩn hóa
        tv_h = np.abs(h[1:, :] - h[:-1, :]).mean()
        tv_w = np.abs(h[:, 1:] - h[:, :-1]).mean()
        tv_norm = float((tv_h + tv_w) / mean_val)

        # 2. Tỉ lệ năng lượng trong top 10% pixel mạnh nhất
        flat = h.ravel()
        k10 = max(1, int(0.10 * flat.size))
        top10_sum = float(np.partition(flat, -k10)[-k10:].sum())
        total_sum = float(flat.sum()) + 1e-8
        top10_mass = top10_sum / total_sum

        # 3. Phương sai giữ lại sau khi làm mờ khối 16x16
        t_h = torch.from_numpy(h).unsqueeze(0).unsqueeze(0)
        pooled = F.avg_pool2d(t_h, kernel_size=16, stride=16)
        blurred = F.interpolate(pooled, size=h.shape, mode="nearest").squeeze().numpy()
        var_orig = float(np.var(h)) + 1e-8
        blk16_r2 = float(np.var(blurred) / var_orig)

        # 4. Localization gain (chỉ tính khi có ground-truth mask / bbox)
        loc_gain: Optional[float] = None
        if object_mask is not None and object_mask.sum() > 0:
            mask_bool = object_mask > 0
            energy_in = float(h[mask_bool].sum()) / total_sum
            area_ratio = float(mask_bool.mean()) + 1e-8
            loc_gain = round(energy_in / area_ratio, 4)

        return {
            "tv_norm": round(tv_norm, 4),
            "top10_mass": round(top10_mass, 4),
            "blk16_r2": round(blk16_r2, 4),
            "loc_gain": loc_gain,
        }


def run_selftest():
    """Kiểm chứng tính đúng đắn của MetricsEngine trên mô hình tổng hợp có lời giải chuẩn."""

    class SyntheticBoxModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Lớp 1 có logit bằng tổng giá trị pixel ở góc trên trái [0:64, 0:64]
            box_score = x[:, :, :64, :64].mean(dim=(1, 2, 3)) * 10.0
            return torch.stack([torch.zeros_like(box_score), box_score], dim=1)

    model = SyntheticBoxModel().eval()
    engine = MetricsEngine(
        model, patch_size=16, steps=49, del_baseline="mean", ins_baseline="mean", seed=42
    )
    x = torch.ones(1, 3, 224, 224)

    oracle = np.zeros((224, 224), dtype=np.float32)
    oracle[:64, :64] = 1.0
    anti_oracle = 1.0 - oracle
    rng = np.random.default_rng(42)
    rand_map = rng.random((224, 224), dtype=np.float32)

    res_oracle = engine.evaluate_faithfulness(x, oracle, target=1)
    res_rand = engine.evaluate_faithfulness(x, rand_map, target=1)
    res_anti = engine.evaluate_faithfulness(x, anti_oracle, target=1)

    assert res_oracle["del_auc"] < res_rand["del_auc"] < res_anti["del_auc"], "Lỗi thứ tự Deletion!"
    assert res_oracle["ins_auc"] > res_rand["ins_auc"] > res_anti["ins_auc"], "Lỗi thứ tự Insertion!"
    print(
        f"SELFTEST PASS ✓ | Del: oracle={res_oracle['del_auc']:.3f} < "
        f"rand={res_rand['del_auc']:.3f} < anti={res_anti['del_auc']:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="selftest")
    args = parser.parse_args()
    if args.mode == "selftest":
        run_selftest()