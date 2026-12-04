"""Chuẩn hóa ảnh do người dùng tải lên Web Demo (Tuần 5 - Thành viên 1).

Xử lý các ca dễ gây lỗi hoặc làm sai kết quả khi người dùng upload ảnh bất kỳ:
  - Ảnh chụp điện thoại có thẻ EXIF xoay (ảnh dọc bị nằm ngang).
  - Ảnh PNG/RGBA, ảnh palette (P) có nền trong suốt -> ghép lên nền trắng.
  - Ảnh xám (L), CMYK, 1-bit, ảnh 16-bit (I;16) -> RGB 8-bit.
  - Mảng numpy kiểu float (0..1 hoặc 0..255), ảnh xám 2 chiều, (H, W, 1).
  - Ảnh rất lớn (ảnh dọc/ngang 4000-8000 px) -> thu nhỏ trước, giữ nguyên tỉ lệ.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1024
WHITE = (255, 255, 255)
_16BIT_MODES = ("I", "I;16", "I;16B", "I;16L")


def _numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Đưa mảng numpy (uint8 hoặc float) về ảnh PIL."""
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _to_rgb(img: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    """Chuyển mọi mode ảnh về RGB 8-bit; phần trong suốt được ghép lên nền `background`."""
    if img.mode in _16BIT_MODES:
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8), mode="L")

    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA", "PA"):
        img = img.convert("RGBA")
        canvas = Image.new("RGB", img.size, background)
        canvas.paste(img, mask=img.getchannel("A"))
        return canvas
    return img.convert("RGB")


def load_user_image(
    image: Any,
    max_side: int = MAX_SIDE,
    background: tuple[int, int, int] = WHITE,
) -> Image.Image:
    """Nhận ảnh PIL / numpy / đường dẫn file và trả về ảnh PIL RGB an toàn cho mô hình."""
    if image is None:
        raise ValueError("Chưa có ảnh đầu vào.")
    if isinstance(image, str):
        img = Image.open(image)
        img.load()
    elif isinstance(image, np.ndarray):
        img = _numpy_to_pil(image)
    elif isinstance(image, Image.Image):
        img = image
    else:
        raise TypeError(f"Không hỗ trợ kiểu ảnh đầu vào: {type(image)}")

    img = ImageOps.exif_transpose(img)  # xoay đúng chiều ảnh chụp điện thoại
    img = _to_rgb(img, background)

    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return img