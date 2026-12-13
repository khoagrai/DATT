# Giải thích kết quả của mô hình Computer Vision (Đề tài 4 — Explainable AI)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Captum](https://img.shields.io/badge/XAI-Captum-orange.svg)](https://captum.ai/)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-yellow.svg)](https://www.gradio.app/)

Hệ thống thực nghiệm định lượng và giao diện trực quan hóa đánh giá **độ trung thực (Faithfulness)** và **tính hợp lệ (Sanity Checks)** của các phương pháp Explainable AI (XAI) trên bài toán phân loại ảnh, đối chiếu trực tiếp hai họ kiến trúc **CNN** (`ResNet50`, `DenseNet121`, `VGG16`, `EfficientNet-B0`, `MobileNetV3-Large`, `ResNet18`) và **Vision Transformer** (`ViT-B/16`).

---

## 1. Mục tiêu & Điểm nhấn kỹ thuật

* **Kiến trúc thống nhất (`Single Source of Truth`):** Dùng chung lõi xử lý `src/xai_core.py` và `src/evaluation_metrics.py` cho cả pipeline chạy benchmark hàng loạt lẫn giao diện Web Demo tương tác, đảm bảo mọi chỉ số tái lập được 100%.
* **Đánh giá định lượng đa chiều:** Cài đặt vector hóa **Deletion / Insertion AUC (Pixel-Flipping)** kèm cơ chế phá hòa tất định (*deterministic tie-breaking*) để loại bỏ thiên lệch quét lưới trên các bản đồ nhiệt nội suy như Grad-CAM, kết hợp các thước đo đặc trưng bản đồ (`tv_norm`, `top10_mass`, `blk16_r2`, `loc_gain`).
* **Khắc phục sụp đổ XAI trên Vision Transformer:** Giải quyết hiện tượng Grad-CAM mất tác dụng trên `ViT-B/16` bằng phương pháp trích xuất trực tiếp trọng số chú ý đa đầu (*Multi-Head Attention*) để tính **Attention Rollout** và **Attention × Gradient (Grad-SAM)**.
* **Kiểm định tiên quyết nghiêm ngặt:** Tích hợp kiểm định hội tụ **Integrated Gradients** theo tiên đề *Completeness* ($|\text{convergence delta}| < 0.1$) và kiểm định **Cascading Model-Parameter Randomization** (Adebayo et al., 2018) để loại bỏ các phương pháp chỉ hoạt động như bộ dò biên ảnh.

---

## 2. Cấu trúc thư mục dự án

```text
DATT/
├── app.py                          # Giao diện Web Prototype Demo (Gradio 3 tab)
├── pyproject.toml                  # Cấu hình pytest tự động nhận diện package src
├── requirements.txt                # Danh sách thư viện phụ thuộc
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── xai_core.py                 # Registry 7 mô hình (CNN + ViT) & 9 thuật toán XAI
│   ├── evaluation_metrics.py       # MetricsEngine (Deletion/Insertion AUC, Map stats, selftest)
│   └── experiment_store.py         # Định dạng lưu trữ thống nhất (CSV, JSON, NPZ, hỗ trợ resume)
├── scripts/
│   ├── prepare_sample_data.py      # Tải nhanh tập dữ liệu kiểm thử chuẩn ImageNet (Imagenette)
│   ├── run_prerequisites.py        # Thí nghiệm tiên quyết E5.4 (Hội tụ IG) & E5.5 (Sanity Check)
│   ├── run_experiment.py           # Chạy benchmark định lượng hàng loạt (resumable)
│   └── analyze_and_plot.py         # Kiểm định Wilcoxon + Holm-Bonferroni & xuất biểu đồ báo cáo
├── tests/
│   └── test_metrics.py             # Unit tests tự động (pytest)
├── data/                           # Thư mục chứa dữ liệu ảnh đầu vào (ignored trên Git)
├── experiments/                    # Thư mục lưu kết quả thô từng lượt chạy (ignored trên Git)
├── docs/                           # Thư mục chứa báo cáo và slide
│   ├── Báo cáo Đồ án Tổng hợp - Giải thích Mô hình Computer Vision.pptx     
│   └──  BaoCao_DATT.pdf
└── reports/figures/                # Bảng tổng hợp & 5 biểu đồ phân tích chuẩn báo cáo
```

---

## 3. Cài đặt môi trường & Kiểm thử

### 3.1. Tạo môi trường ảo và cài thư viện

```bash
git clone https://github.com/khoagrai/DATT.git
cd DATT

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3.2. Kiểm tra tính đúng đắn của hệ thống

```bash
# Kiểm chứng thuật toán Deletion/Insertion AUC trên mô hình tổng hợp có lời giải chuẩn
python -m src.evaluation_metrics selftest

# Chạy toàn bộ unit tests cho CNN, ViT và ExperimentStore
python -m pytest tests/ -q
```

---

## 4. Hướng dẫn chạy Thực nghiệm & Web Demo

### Bước 1: Chuẩn bị dữ liệu ảnh
Đặt tập ảnh kiểm thử (ImageNet / PASCAL VOC) vào thư mục `data/val_subset`, hoặc chạy script tải nhanh 100 ảnh chuẩn ImageNet-1k (Imagenette):

```bash
python -m scripts.prepare_sample_data
```

### Bước 2: Chạy các thí nghiệm tiên quyết (Kế hoạch v2.0)

```bash
# E5.4: Kiểm định hội tụ Integrated Gradients (tìm số bước tích phân đạt |delta| < 0.1)
python -m scripts.run_prerequisites --task e54 --model resnet50 --data-dir data/val_subset --max-images 30 --out experiments/e54_resnet50.json

# E5.5: Sanity Check Adebayo (phá ngẫu nhiên trọng số từng tầng từ đỉnh xuống đáy mạng)
python -m scripts.run_prerequisites --task e55 --model vit_b_16 --data-dir data/val_subset --max-images 30 --out experiments/e55_vit.json
```

### Bước 3: Chạy Benchmark định lượng hàng loạt
Pipeline hỗ trợ **resume tự động**: nếu tiến trình bị ngắt giữa chừng, chỉ cần truyền lại `--run-id` của thư mục đang chạy trong `experiments/` để tiếp tục mà không phải tính lại các cặp đã hoàn thành.

```bash
# Chạy trên kiến trúc CNN (ResNet50)
python -m scripts.run_experiment --model resnet50 --data-dir data/val_subset --ig-steps 128

# Chạy trên kiến trúc Vision Transformer (ViT-B/16)
python -m scripts.run_experiment --model vit_b_16 --data-dir data/val_subset --ig-steps 128
```

### Bước 4: Tổng hợp thống kê & Xuất biểu đồ báo cáo

```bash
python -m scripts.analyze_and_plot --exp-dir experiments --data-dir data/val_subset --out-dir reports/figures
```

Kết quả xuất ra tại `reports/figures/` bao gồm:
* `table1_summary.md` & `table1_quantitative_comparison.csv`: Bảng xếp hạng kèm kiểm định ghép cặp Wilcoxon + hiệu chỉnh Holm-Bonferroni.
* `fig1_faithfulness_curves.png`: Đường cong Deletion & Insertion trung bình.
* `fig2_ig_convergence.png`: Đường hội tụ Integrated Gradients theo `n_steps` và `baseline`.
* `fig3_adebayo_sanity_check.png`: Đường suy giảm tương quan Spearman ($\rho$) qua các mức phá trọng số.
* `fig4_confidence_paradox.png`: Phân tích nghịch lý độ tin cậy giữa CNN và ViT.
* `fig5_error_case_studies.png`: Trực quan hóa các trường hợp lỗi sai và thất bại cá thể.

### Bước 5: Khởi chạy giao diện Web Demo (Gradio)

```bash
python app.py
# Tạo link public tạm thời để trình bày trực tiếp:
python app.py --share
```

Truy cập địa chỉ `http://127.0.0.1:7860` trên trình duyệt để sử dụng 3 chế độ: **Phân tích đơn phương pháp**, **So sánh đa phương pháp song song**, và **Giải thích chỉ số**.

---

## 5. Nhóm thực hiện

* **Nguyễn Đỗ Đăng Khoa** — MSSV: `2311615`
* **Bùi Đình Hoàng Hùng** — MSSV: `1913599`
