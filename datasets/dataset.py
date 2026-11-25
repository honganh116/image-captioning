import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as transforms
from datasets.vocab import Vocabulary


def get_eval_transform():
    """Transform chuẩn hóa xác định (deterministic) cho Validation / Test / Inference."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_train_transform():
    """Data Augmentation chống overfitting cho tập Train trên UIT-ViIC (2.692 ảnh)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class ImageCaptionDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        annotations: list[dict],
        vocab: Vocabulary,
        transform=None,
        augment: bool = False,
    ):
        self.image_dir = image_dir
        self.annotations = annotations  # List of {"image": "filename.jpg", "caption": "..."}
        self.vocab = vocab
        self.augment = augment
        if transform is not None:
            self.transform = transform
        else:
            self.transform = get_train_transform() if augment else get_eval_transform()
        # Tiền xử lý tách từ & số hóa 1 lần khi khởi tạo Dataset để tăng tốc DataLoader qua nhiều epoch
        sos_id = self.vocab.stoi["<sos>"]
        eos_id = self.vocab.stoi["<eos>"]
        self.encoded_captions = [
            torch.tensor(
                [sos_id, *self.vocab.numericalize(item["caption"]), eos_id],
                dtype=torch.long,
            )
            for item in self.annotations
        ]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        item = self.annotations[index]
        img_path = os.path.join(self.image_dir, item["image"])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, self.encoded_captions[index]


class CollateFn:
    def __init__(self, pad_idx: int = 0):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images = torch.stack([item[0] for item in batch], dim=0)
        captions = [item[1] for item in batch]
        targets = pad_sequence(captions, batch_first=True, padding_value=self.pad_idx)
        return images, targets


if __name__ == "__main__":
    import json
    import tempfile
    import yaml
    from torch.utils.data import DataLoader

    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    # 1. Nạp từ điển (hỗ trợ outputs/vocab.pkl và data/vocab.pkl)
    vocab_path = cfg.get("vocab_path", "outputs/vocab.pkl")
    if not os.path.exists(vocab_path) and os.path.exists("data/vocab.pkl"):
        vocab_path = "data/vocab.pkl"

    vocab = Vocabulary()
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
        print(f"Đã nạp vocab thành công từ '{vocab_path}' ({len(vocab)} từ).")
    else:
        print(f"[Cảnh báo] Chưa tìm thấy file vocab tại '{vocab_path}', sử dụng vocab tạm...")
        vocab.build_vocabulary(["Một chú chó đang chạy trên bãi cỏ xanh ."])

    pad_idx = vocab.stoi["<pad>"]
    assert pad_idx == 0, "<pad> phải có index 0"

    # 2. Đọc annotations
    ann_path = cfg.get("annotations_path", "data/uit-viic/captions_train.json")
    if not os.path.exists(ann_path) and os.path.exists("uit-viic/captions_train.json"):
        print(f"[Fallback] Sử dụng '{ann_path}' dự phòng từ 'uit-viic/captions_train.json'.")
        ann_path = "uit-viic/captions_train.json"

    temp_img_dir = None
    if os.path.exists(ann_path):
        with open(ann_path, encoding="utf-8") as f:
            annotations = json.load(f)
        image_dir = cfg["image_dir"]
    else:
        print("[Thông báo] File chú thích thực chưa tồn tại. Tạo dữ liệu giả lập để kiểm thử...")
        temp_img_dir = tempfile.TemporaryDirectory()
        image_dir = temp_img_dir.name
        annotations = [
            {"image": f"sample_{i:02d}.jpg", "caption": f"Chú chó nhỏ đang chơi bóng trên sân số {i} ."}
            for i in range(16)
        ]
        for item in annotations:
            img = Image.new("RGB", (224, 224), color=(100, 150, 200))
            img.save(os.path.join(image_dir, item["image"]))

    # 3. Kiểm tra thiếu ảnh
    missing = {
        a["image"] for a in annotations
        if not os.path.exists(os.path.join(image_dir, a["image"]))
    }
    print(f"Số ảnh thiếu: {len(missing)} ảnh duy nhất trong tổng số {len(annotations)} câu chú thích.")

    if missing:
        valid_ann = [a for a in annotations if a["image"] not in missing]
        if not valid_ann:
            print("[Fallback] Không tìm thấy ảnh thực tế trên đĩa. Tự động sinh ảnh mẫu để chạy kiểm thử luồng...")
            temp_img_dir = tempfile.TemporaryDirectory()
            image_dir = temp_img_dir.name
            annotations = [
                {"image": f"sample_{i:02d}.jpg", "caption": a["caption"]}
                for i, a in enumerate(annotations[:16])
            ]
            for item in annotations:
                img = Image.new("RGB", (224, 224), color=(100 + (item["image"].__hash__() % 100), 150, 200))
                img.save(os.path.join(image_dir, item["image"]))
        else:
            annotations = valid_ann
            print(f"Đã lọc còn {len(annotations)} mẫu ảnh có sẵn trên đĩa.")

    # 4. Kiểm tra 1 mẫu đơn lẻ: __getitem__ + Resize/Normalize + <sos>/<eos>
    dataset = ImageCaptionDataset(image_dir, annotations, vocab)
    img, cap = dataset[0]
    print("1 mẫu:", tuple(img.shape), cap.tolist())
    assert img.shape == (3, 224, 224), f"Kích thước ảnh không đúng: {img.shape}"
    assert cap[0] == vocab.stoi["<sos>"] and cap[-1] == vocab.stoi["<eos>"], "Thiếu token <sos> hoặc <eos>"

    # 5. Chạy các batch qua DataLoader, đẩy lên thiết bị
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0 if os.name == "nt" else cfg.get("num_workers", 2)
    loader = DataLoader(
        dataset,
        batch_size=min(cfg.get("batch_size", 32), max(1, len(dataset))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=CollateFn(pad_idx=pad_idx),
    )

    for i, (images, captions) in enumerate(loader):
        if i == 10:
            break
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        if i == 0:
            print("Batch Images shape  :", images.shape)
            print("Batch Captions shape:", captions.shape)

        # Kiểm tra padding: phần sau độ dài thực câu chỉ toàn <pad>
        lengths = (captions != pad_idx).sum(dim=1)
        assert lengths.max() == captions.size(1), "max_seq_len phải bằng câu dài nhất batch"
        for row, L in zip(captions, lengths):
            assert (row[L:] == pad_idx).all(), "Phần đệm phải là <pad>=0"

        mem = torch.cuda.memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
        print(f"Batch {i}: captions {tuple(captions.shape)} | GPU mem: {mem:.1f} MB")

    if temp_img_dir is not None:
        temp_img_dir.cleanup()

    print("[PASS] DataLoader chạy qua các batch không lỗi 100%!")
