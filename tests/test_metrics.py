import numpy as np
import torch

from src.evaluation_metrics import MetricsEngine, run_selftest
from src.experiment_store import ExperimentStore
from src.xai_core import XAIExplainer, load_model


def test_metrics_selftest():
    run_selftest()


def test_resnet50_methods_shape_and_range():
    model = load_model("resnet50", pretrained=False)
    exp = XAIExplainer(model, "resnet50")
    x = torch.randn(1, 3, 224, 224)
    try:
        for m in ["random", "saliency", "input_x_grad", "gradcam", "gradcam_pp"]:
            out = exp.explain(x, method=m)
            hm = out["heatmap"]
            assert hm.shape == (224, 224)
            assert 0.0 <= float(hm.min()) and float(hm.max()) <= 1.0
    finally:
        exp.close()


def test_vit_attention_methods():
    model = load_model("vit_b_16", pretrained=False)
    exp = XAIExplainer(model, "vit_b_16")
    x = torch.randn(1, 3, 224, 224)
    try:
        for m in ["attn_rollout", "attn_grad"]:
            out = exp.explain(x, method=m)
            assert out["heatmap"].shape == (224, 224)
    finally:
        exp.close()


def test_experiment_store_resume(tmp_path):
    store = ExperimentStore(base_dir=str(tmp_path), run_id="test_run")
    curve = np.zeros(10, dtype=np.float32)
    store.append_record(
        {
            "image_id": "img_001",
            "method": "random",
            "del_auc": 0.3,
            "ins_auc": 0.2,
            "latency_ms": 1.0,
            "tv_norm": 0.7,
            "blk16_r2": 0.01,
        },
        del_curve=curve,
        ins_curve=curve,
    )
    assert ("img_001", "random") in store.get_completed_keys()