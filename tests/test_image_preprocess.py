"""
Kiểm thử hàm tiền xử lý ảnh người dùng tải lên Web Demo (Tuần 5 - Thành viên 1).

Chạy kiểm thử:
    python -m tests.test_image_preprocess
"""
from __future__ import annotations

import io
import os
import tempfile

import numpy as np
from PIL import Image

from datasets.image_utils import load_user_image
from models.baseline_inference import get_image_transform

TRANSFORM = get_image_transform()


def _assert_model_ready(img: Image.Image) -> None:
    assert img.mode == "RGB", f"Ảnh phải là RGB, nhận {img.mode}"
    x = TRANSFORM(img)
    assert tuple(x.shape) == (3, 224, 224), f"Sai shape tensor: {tuple(x.shape)}"


def _reopen(img: Image.Image, fmt: str, **kwargs) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    buf.seek(0)
    return Image.open(buf)


def test_rgba_png_background_white() -> None:
    src = Image.new("RGBA", (300, 200), (255, 0, 0, 0))  # đỏ nhưng trong suốt hoàn toàn
    out = load_user_image(_reopen(src, "PNG"))
    _assert_model_ready(out)
    assert out.getpixel((0, 0)) == (255, 255, 255), "Nền trong suốt phải thành nền trắng"
    print("[PASS] 1/7: PNG RGBA trong suốt -> RGB nền trắng")


def test_other_pil_modes() -> None:
    pal = Image.new("P", (120, 80))
    pal.info["transparency"] = 0
    i16 = Image.new("I;16", (120, 80))
    i16.putpixel((0, 0), 5000)
    for name, img in {
        "P (palette + trong suốt)": pal,
        "L (ảnh xám)": Image.new("L", (120, 80), 128),
        "LA": Image.new("LA", (120, 80)),
        "CMYK": Image.new("CMYK", (120, 80)),
        "1-bit": Image.new("1", (120, 80)),
        "I;16 (16-bit)": i16,
    }.items():
        out = load_user_image(img)
        _assert_model_ready(out)
    print("[PASS] 2/7: P / L / LA / CMYK / 1-bit / 16-bit -> RGB")


def test_numpy_inputs() -> None:
    for name, arr in {
        "float 0..1": np.random.rand(200, 300, 3),
        "float 0..255": np.random.rand(200, 300, 3) * 255,
        "xám 2 chiều": np.zeros((200, 300), np.uint8),
        "(H, W, 1)": np.zeros((200, 300, 1), np.uint8),
        "RGBA uint8": np.zeros((200, 300, 4), np.uint8),
    }.items():
        out = load_user_image(arr)
        _assert_model_ready(out)
        assert out.size == (300, 200), f"{name}: sai kích thước {out.size}"
    print("[PASS] 3/7: numpy float / xám / (H,W,1) / RGBA -> RGB")


def test_exif_portrait_photo() -> None:
    src = Image.new("RGB", (400, 200))
    exif = src.getexif()
    exif[0x0112] = 6  # Orientation = xoay 90 độ (ảnh dọc chụp từ điện thoại)
    out = load_user_image(_reopen(src, "JPEG", exif=exif))
    _assert_model_ready(out)
    assert out.size == (200, 400), f"Ảnh dọc phải được xoay đúng chiều, nhận {out.size}"
    print("[PASS] 4/7: Ảnh điện thoại có EXIF Orientation được xoay đúng chiều")


def test_large_portrait_and_landscape() -> None:
    for size, expected in [((3000, 6000), (512, 1024)), ((8000, 2000), (1024, 256))]:
        out = load_user_image(Image.new("RGB", size))
        _assert_model_ready(out)
        assert out.size == expected, f"{size}: mong đợi {expected}, nhận {out.size}"
    small = load_user_image(Image.new("RGB", (64, 48)))
    assert small.size == (64, 48), "Ảnh nhỏ không được phóng to/thu nhỏ"
    print("[PASS] 5/7: Ảnh dọc/ngang rất lớn được thu nhỏ, giữ tỉ lệ; ảnh nhỏ giữ nguyên")


def test_file_path_input() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "logo.png")
        Image.new("RGBA", (50, 50), (0, 0, 255, 0)).save(path)
        out = load_user_image(path)
        _assert_model_ready(out)
    print("[PASS] 6/7: Đầu vào là đường dẫn file PNG")


def test_invalid_inputs() -> None:
    for bad in (None, 123):
        try:
            load_user_image(bad)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"Phải báo lỗi rõ ràng với đầu vào {bad!r}")
    print("[PASS] 7/7: Đầu vào None / sai kiểu báo lỗi rõ ràng")


if __name__ == "__main__":
    test_rgba_png_background_white()
    test_other_pil_modes()
    test_numpy_inputs()
    test_exif_portrait_photo()
    test_large_portrait_and_landscape()
    test_file_path_input()
    test_invalid_inputs()
    print("\nTất cả kiểm thử tiền xử lý ảnh đã PASS.")