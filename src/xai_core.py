from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from captum.attr import InputXGradient, IntegratedGradients, NoiseTunnel, Saliency

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_SPECS: Dict[str, Tuple[Callable, object, str]] = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT, "cnn"),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, "cnn"),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT, "cnn"),
    "vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT, "cnn"),
    "mobilenet_v3_large": (
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.DEFAULT,
        "cnn",
    ),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.DEFAULT,
        "cnn",
    ),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.DEFAULT, "vit"),
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transform(img_size: int = 224) -> T.Compose:
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_image(
    img: Image.Image, img_size: int = 224, device: Optional[torch.device] = None
) -> Tuple[Image.Image, torch.Tensor]:
    device = device or get_device()
    rgb = img.convert("RGB")
    resized = rgb.resize((img_size, img_size))
    tensor = get_transform(img_size)(rgb).unsqueeze(0).to(device)
    return resized, tensor


def load_model(
    model_name: str, pretrained: bool = True, device: Optional[torch.device] = None
) -> nn.Module:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Model không hợp lệ: {model_name}. Hỗ trợ: {list(MODEL_SPECS)}")
    device = device or get_device()
    builder, weights, _ = MODEL_SPECS[model_name]
    model = builder(weights=weights if pretrained else None)
    return model.to(device).eval()


def get_cnn_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    if model_name in ("resnet50", "resnet18"):
        return model.layer4[-1]
    if model_name == "densenet121":
        return model.features.denseblock4
    if model_name == "vgg16":
        return model.features[-1]
    if model_name in ("mobilenet_v3_large", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(f"{model_name} không phải kiến trúc CNN có target layer mặc định.")


def normalize_heatmap(h: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(h, torch.Tensor):
        arr = h.detach().cpu().float().numpy()
    else:
        arr = np.asarray(h, dtype=np.float32)
    h_min, h_max = float(arr.min()), float(arr.max())
    if h_max - h_min < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - h_min) / (h_max - h_min + 1e-8)).astype(np.float32)


def overlay_heatmap(
    raw_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    h_size = (heatmap.shape[1], heatmap.shape[0])
    img_np = np.array(raw_img.resize(h_size))
    hm_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_np, 1.0 - alpha, hm_color, alpha, 0)


class _CNNGradCAMHook:
    def __init__(self, target_layer: nn.Module):
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.fh = target_layer.register_forward_hook(self._save_act)
        self.bh = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _inp, out):
        self.activations = out

    def _save_grad(self, _m, _gin, gout):
        self.gradients = gout[0]

    def remove(self):
        self.fh.remove()
        self.bh.remove()


class _ViTAttentionHook:
    def __init__(self, vit_model: nn.Module):
        self.attn_maps: List[torch.Tensor] = []
        self.handles = []
        for block in vit_model.encoder.layers:
            mha = block.self_attention
            self.handles.append(
                mha.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
            )
            self.handles.append(mha.register_forward_hook(self._fwd_hook))

    @staticmethod
    def _pre_hook(_m, args, kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        return args, kwargs

    def _fwd_hook(self, _m, _inp, out):
        attn_w = out[1]
        if attn_w is not None:
            if attn_w.requires_grad:
                attn_w.retain_grad()
            self.attn_maps.append(attn_w) 

    def clear(self):
        self.attn_maps.clear()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class XAIExplainer:
    """Giao diện thống nhất cho toàn bộ các phương pháp XAI trên CNN và ViT."""

    CNN_METHODS = [
        "random",
        "saliency",
        "input_x_grad",
        "smoothgrad",
        "smoothgrad_sq",
        "gradcam",
        "gradcam_pp",
        "ig",
    ]
    VIT_METHODS = [
        "random",
        "saliency",
        "input_x_grad",
        "smoothgrad",
        "smoothgrad_sq",
        "ig",
        "attn_rollout",
        "attn_grad",
        "gradcam",  # Giữ lại để đối chứng sụp đổ trên ViT
    ]

    def __init__(self, model: nn.Module, model_name: str, seed: int = 42):
        self.model = model.eval()
        self.model_name = model_name
        self.arch_type = MODEL_SPECS[model_name][2]
        self.device = next(model.parameters()).device
        self.seed = seed

        self.saliency = Saliency(self.model)
        self.ig = IntegratedGradients(self.model)
        self.ixg = InputXGradient(self.model)

        self.cnn_hook: Optional[_CNNGradCAMHook] = None
        self.vit_hook: Optional[_ViTAttentionHook] = None
        if self.arch_type == "cnn":
            self.cnn_hook = _CNNGradCAMHook(get_cnn_target_layer(self.model, model_name))
        elif self.arch_type == "vit":
            self.vit_hook = _ViTAttentionHook(self.model)

    def available_methods(self) -> List[str]:
        return self.CNN_METHODS if self.arch_type == "cnn" else self.VIT_METHODS

    def _raw_grad(self, inputs: torch.Tensor, target: int) -> torch.Tensor:
        inp = inputs.detach().requires_grad_(True)
        out = self.model(inp)
        score = out[:, target].sum()
        self.model.zero_grad()
        score.backward()
        return inp.grad.detach()

    def explain(
        self,
        x: torch.Tensor,
        method: str,
        target: Optional[int] = None,
        ig_steps: int = 128,
        sg_samples: int = 32,
        sg_stdev: float = 0.15,
    ) -> Dict[str, object]:
        x = x.to(self.device)
        img_size = x.shape[-1]

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
            if target is None:
                target = int(probs.argmax(dim=1).item())
            target_prob = float(probs[0, target].item())

        t0 = time.perf_counter()
        conv_delta: Optional[float] = None

        if method == "random":
            rng = np.random.default_rng(self.seed)
            heatmap = rng.random((img_size, img_size), dtype=np.float32)

        elif method == "saliency":
            grad = self._raw_grad(x, target)
            saliency = grad.abs().max(dim=1)[0].squeeze(0)
            heatmap = normalize_heatmap(saliency)

        elif method == "input_x_grad":
            inp = x.detach().requires_grad_(True)
            attr = self.ixg.attribute(inp, target=target)
            heatmap = normalize_heatmap(attr.abs().sum(dim=1).squeeze(0))

        elif method in ("smoothgrad", "smoothgrad_sq"):
            nt = NoiseTunnel(self.saliency)
            nt_type = "smoothgrad_sq" if method == "smoothgrad_sq" else "smoothgrad"
            attr = nt.attribute(
                x,
                nt_type=nt_type,
                nt_samples=sg_samples,
                nt_samples_batch_size=8,
                stdevs=sg_stdev,
                target=target,
                abs=False,
            )
            heatmap = normalize_heatmap(attr.abs().max(dim=1)[0].squeeze(0))

        elif method == "ig":
            baseline = torch.zeros_like(x)
            attr, delta = self.ig.attribute(
                x,
                baselines=baseline,
                target=target,
                n_steps=ig_steps,
                method="gausslegendre",
                return_convergence_delta=True,
            )
            conv_delta = float(delta.abs().item())
            heatmap = normalize_heatmap(attr.abs().sum(dim=1).squeeze(0))

        elif method in ("gradcam", "gradcam_pp"):
            heatmap = self._compute_gradcam(x, target, img_size, plus_plus=(method == "gradcam_pp"))

        elif method in ("attn_rollout", "attn_grad"):
            if self.vit_hook is None:
                raise ValueError(f"{method} chỉ áp dụng cho mô hình ViT.")
            heatmap = self._compute_vit_attention(
                x, target, img_size, use_grad=(method == "attn_grad")
            )
        else:
            raise ValueError(f"Phương pháp XAI chưa hỗ trợ: {method}")

        
        
        if self.vit_hook is not None:
            self.vit_hook.clear()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "heatmap": heatmap,
            "target": target,
            "prob": target_prob,
            "latency_ms": round(latency_ms, 2),
            "convergence_delta": conv_delta,
        }

    def _compute_gradcam(
        self, x: torch.Tensor, target: int, img_size: int, plus_plus: bool = False
    ) -> np.ndarray:
        self.model.zero_grad()
        if self.arch_type == "cnn" and self.cnn_hook is not None:
            logits = self.model(x)
            logits[0, target].backward()
            grads = self.cnn_hook.gradients[0]
            acts = self.cnn_hook.activations[0]

            if plus_plus:
                g2, g3 = grads.pow(2), grads.pow(3)
                denom = 2.0 * g2 + acts.sum(dim=(1, 2), keepdim=True) * g3 + 1e-7
                alpha = g2 / denom
                weights = (alpha * F.relu(grads)).sum(dim=(1, 2), keepdim=True)
            else:
                weights = grads.mean(dim=(1, 2), keepdim=True)

            cam = F.relu((weights * acts).sum(dim=0))
            cam = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=(img_size, img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            return normalize_heatmap(cam)

        # Fallback Grad-CAM cho ViT (reshape 196 patch tokens -> 14x14)
        acts_holder, grads_holder = {}, {}
        target_ln = self.model.encoder.layers[-1].ln_1
        fh = target_ln.register_forward_hook(lambda _m, _i, o: acts_holder.update({"v": o}))
        bh = target_ln.register_full_backward_hook(
            lambda _m, _gi, go: grads_holder.update({"v": go[0]})
        )
        try:
            logits = self.model(x)
            logits[0, target].backward()
            acts = acts_holder["v"][0, 1:, :]  # (196, 768)
            grads = grads_holder["v"][0, 1:, :]
            weights = grads.mean(dim=0, keepdim=True)
            cam = F.relu((acts * weights).sum(dim=1)).reshape(1, 1, 14, 14)
            cam = F.interpolate(
                cam, size=(img_size, img_size), mode="bilinear", align_corners=False
            ).squeeze()
            return normalize_heatmap(cam)
        finally:
            fh.remove()
            bh.remove()

    def _compute_vit_attention(
        self, x: torch.Tensor, target: int, img_size: int, use_grad: bool
    ) -> np.ndarray:
        assert self.vit_hook is not None
        self.vit_hook.clear()
        self.model.zero_grad()

        logits = self.model(x)
        if use_grad:
            logits[0, target].backward()

        num_tokens = self.vit_hook.attn_maps[0].shape[-1]
        rollout = torch.eye(num_tokens, device=self.device)

        for attn in self.vit_hook.attn_maps:
            if use_grad and attn.grad is not None:
                cam = (attn * F.relu(attn.grad)).mean(dim=1)[0]
            else:
                cam = attn.mean(dim=1)[0]
            cam = 0.5 * cam + 0.5 * torch.eye(num_tokens, device=self.device)
            cam = cam / (cam.sum(dim=-1, keepdim=True) + 1e-8)
            rollout = torch.matmul(cam, rollout)

        cls_attn = rollout[0, 1:]
        grid = int(np.sqrt(cls_attn.numel()))
        cam_2d = F.interpolate(
            cls_attn.reshape(1, 1, grid, grid),
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze()
        return normalize_heatmap(cam_2d)

    def close(self):
        if self.cnn_hook is not None:
            self.cnn_hook.remove()
        if self.vit_hook is not None:
            self.vit_hook.remove()