from pathlib import Path
from PIL import Image
import torchvision.datasets as datasets


def prepare_val_subset(out_dir: str = "data/val_subset", num_images: int = 100):
    target_path = Path(out_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    raw_dir = Path("data/_raw")

    try:
        print("Đang tải Imagenette (10 lớp chuẩn ImageNet-1k, ~94MB)...")
        ds = datasets.Imagenette(
            root=str(raw_dir), split="val", size="160px", download=True
        )
    except Exception:
        print("Chuyển sang tải CIFAR10 dự phòng...")
        ds = datasets.CIFAR10(root=str(raw_dir), train=False, download=True)

    step = max(1, len(ds) // num_images)
    saved = 0
    for idx in range(0, len(ds), step):
        if saved >= num_images:
            break
        img, label = ds[idx]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB").resize((224, 224))
        img.save(target_path / f"sample_{saved:04d}_cls{label}.jpg", quality=95)
        saved += 1

    print(f"Hoàn tất! Đã lưu {saved} ảnh vào: {target_path.resolve()}")


if __name__ == "__main__":
    prepare_val_subset()