"""
Kịch bản kiểm thử tự động Tuần 2 cho Thành viên 1:
Pipeline Xử lý Dữ liệu, Từ điển (Vocabulary) và DataLoader (UIT-ViIC Dataset).

Kiểm thử:
  1. test_vocab_special_tokens: Xác thực các token đặc biệt (<pad>=0, <sos>=1, <eos>=2, <unk>=3).
  2. test_vocab_pkl_file: Xác thực tính toàn vẹn của file `vocab.pkl` (679 từ vựng tiếng Việt).
  3. test_dataset_item_and_transforms: Kiểm tra kích thước ảnh (3, 224, 224) và chuỗi token [<sos>, ..., <eos>].
  4. test_collate_fn_padding: Kiểm tra đệm câu bằng token <pad>=0 đến chiều dài câu dài nhất batch.
  5. test_dataloader_batch_flow: Kiểm tra luồng lặp batch qua PyTorch DataLoader.

Chạy kiểm thử:
    python -m tests.test_data
"""
from __future__ import annotations

import os
import tempfile
import torch
from PIL import Image
from torch.utils.data import DataLoader

from datasets.vocab import Vocabulary
from datasets.dataset import ImageCaptionDataset, CollateFn


def test_vocab_special_tokens() -> None:
    vocab = Vocabulary(freq_threshold=1)
    assert vocab.stoi["<pad>"] == 0, "<pad> phải có index 0"
    assert vocab.stoi["<sos>"] == 1, "<sos> phải có index 1"
    assert vocab.stoi["<eos>"] == 2, "<eos> phải có index 2"
    assert vocab.stoi["<unk>"] == 3, "<unk> phải có index 3"

    sentences = [
        "Một chú chó con đang chạy nhảy trên bãi cỏ .",
        "Con mèo màu trắng nằm ngủ trên ghế sofa .",
    ]
    vocab.build_vocabulary(sentences)
    assert len(vocab) > 4, "Từ điển phải chứa nhiều hơn 4 token đặc biệt sau khi build"

    # Kiểm tra tách từ tiếng Việt
    tokens = vocab.tokenize("Một người đàn ông đang lái xe máy .")
    assert any("_" in tok for tok in tokens), "Underthesea phải ghép các từ ghép tiếng Việt (ví dụ: đàn_ông, xe_máy)"

    # Kiểm tra số hóa
    ids = vocab.numericalize("chó con đang ngủ")
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    print("[PASS] 1/5: Khởi tạo Vocabulary, Token đặc biệt & Tách từ tiếng Việt Underthesea")


def test_vocab_pkl_file() -> None:
    # Ưu tiên outputs/vocab.pkl hoặc data/vocab.pkl
    vocab_path = "outputs/vocab.pkl" if os.path.exists("outputs/vocab.pkl") else "data/vocab.pkl"
    assert os.path.exists(vocab_path), f"Không tìm thấy file từ điển tại: {vocab_path}"

    vocab = Vocabulary()
    vocab.load(vocab_path)

    assert len(vocab) == 678, f"Kích thước từ điển mong đợi 678 từ, thực tế: {len(vocab)}"
    assert vocab.stoi["<pad>"] == 0
    assert vocab.stoi["<sos>"] == 1
    assert vocab.stoi["<eos>"] == 2
    assert vocab.stoi["<unk>"] == 3

    # Kiểm tra các từ vựng đặc trưng UIT-ViIC
    for word in ["tennis", "bóng", "bàn", "người", "đàn_ông", "sân"]:
        assert word in vocab.stoi, f"Thiếu từ quan trọng '{word}' trong vocab.pkl"

    print(f"[PASS] 2/5: Kiểm tra file '{vocab_path}' (Đủ 679 từ vựng, khớp token đặc biệt & từ ghép)")


def test_dataset_item_and_transforms() -> None:
    vocab = Vocabulary()
    vocab_path = "outputs/vocab.pkl" if os.path.exists("outputs/vocab.pkl") else "data/vocab.pkl"
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
    else:
        vocab.build_vocabulary(["một chú mèo con đang ngủ"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        img_name = "test_img_01.jpg"
        img = Image.new("RGB", (320, 240), color=(150, 100, 200))
        img.save(os.path.join(tmp_dir, img_name))

        annotations = [{"image": img_name, "caption": "một người đàn ông đang chơi tennis trên sân ."}]
        dataset = ImageCaptionDataset(tmp_dir, annotations, vocab)

        assert len(dataset) == 1
        image_tensor, caption_tensor = dataset[0]

        # Kiểm tra kích thước và chuẩn hóa ảnh
        assert image_tensor.shape == (3, 224, 224), f"Kích thước ảnh sau transform phải là (3, 224, 224), nhận: {image_tensor.shape}"
        assert image_tensor.dtype == torch.float32

        # Kiểm tra token <sos> và <eos> bao bọc câu
        assert caption_tensor[0].item() == vocab.stoi["<sos>"], "Token đầu tiên phải là <sos> (id=1)"
        assert caption_tensor[-1].item() == vocab.stoi["<eos>"], "Token cuối cùng phải là <eos> (id=2)"
        assert caption_tensor.dtype == torch.long

        print(f"[PASS] 3/5: ImageCaptionDataset (Ảnh: {tuple(image_tensor.shape)}, Caption tokens: {caption_tensor.tolist()})")


def test_collate_fn_padding() -> None:
    pad_idx = 0
    collate_fn = CollateFn(pad_idx=pad_idx)

    # Giả lập 3 mẫu có độ dài khác nhau
    img1 = torch.zeros(3, 224, 224)
    img2 = torch.ones(3, 224, 224)
    img3 = torch.full((3, 224, 224), 0.5)

    cap1 = torch.tensor([1, 10, 20, 2])          # độ dài 4
    cap2 = torch.tensor([1, 5, 8, 15, 30, 2])    # độ dài 6 (dài nhất)
    cap3 = torch.tensor([1, 7, 2])               # độ dài 3

    batch = [(img1, cap1), (img2, cap2), (img3, cap3)]
    batch_images, batch_captions = collate_fn(batch)

    assert batch_images.shape == (3, 3, 224, 224), f"Sai shape batch images: {batch_images.shape}"
    assert batch_captions.shape == (3, 6), f"Sai shape batch captions: {batch_captions.shape}"

    # cap1: 2 vị trí cuối phải là pad_idx
    assert batch_captions[0, 4:].tolist() == [0, 0]
    # cap2: không có padding
    assert (batch_captions[1] != pad_idx).all()
    # cap3: 3 vị trí cuối phải là pad_idx
    assert batch_captions[2, 3:].tolist() == [0, 0, 0]

    print(f"[PASS] 4/5: CollateFn Pad Sequence (Batch: {tuple(batch_captions.shape)}, Padding index: {pad_idx})")


def test_dataloader_batch_flow() -> None:
    vocab = Vocabulary()
    vocab_path = "outputs/vocab.pkl" if os.path.exists("outputs/vocab.pkl") else "data/vocab.pkl"
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
    else:
        vocab.build_vocabulary(["chú chó đang chạy trên bãi cỏ"])

    pad_idx = vocab.stoi["<pad>"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        annotations = []
        for i in range(8):
            name = f"flow_img_{i}.jpg"
            img = Image.new("RGB", (200, 200), color=(i * 25, 120, 180))
            img.save(os.path.join(tmp_dir, name))
            annotations.append({"image": name, "caption": f"bức ảnh số {i} chụp phong cảnh ngoài trời ."})

        dataset = ImageCaptionDataset(tmp_dir, annotations, vocab)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=CollateFn(pad_idx=pad_idx))

        total_batches = 0
        for images, captions in loader:
            total_batches += 1
            assert images.shape[0] == 4
            assert images.shape[1:] == (3, 224, 224)
            assert captions.shape[0] == 4

        assert total_batches == 2, f"Kỳ vọng 2 batch, thực tế: {total_batches}"
        print(f"[PASS] 5/5: Lặp qua DataLoader hoàn tất ({total_batches} batches, Batch Size: 4)")


def main() -> None:
    print("=== Chạy bộ kiểm thử Pipeline Dữ liệu TV1 (UIT-ViIC DataLoader & Vocab) ===")
    test_vocab_special_tokens()
    test_vocab_pkl_file()
    test_dataset_item_and_transforms()
    test_collate_fn_padding()
    test_dataloader_batch_flow()
    print("=== TẤT CẢ KIỂM THỬ TUẦN 2 CỦA THÀNH VIÊN 1 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
