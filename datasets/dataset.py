import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as transforms
from datasets.vocab import Vocabulary

class ImageCaptionDataset(Dataset):
    def __init__(self, image_dir: str, annotations: list[dict], vocab: Vocabulary, transform=None):
        self.image_dir = image_dir
        self.annotations = annotations  # List of {"image": "filename.jpg", "caption": "..."}
        self.vocab = vocab
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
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
    import yaml
    from torch.utils.data import DataLoader

    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    vocab = Vocabulary()
    vocab.load(cfg["vocab_path"])
    pad_idx = vocab.stoi["<pad>"]
    assert pad_idx == 0, "<pad> phải có index 0"

    with open(cfg["annotations_path"], encoding="utf-8") as f:
        annotations = json.load(f)

    # (1) Kiểm tra thiếu ảnh TRƯỚC khi chạy -> tránh FileNotFoundError giữa chừng
    missing = {
        a["image"] for a in annotations
        if not os.path.exists(os.path.join(cfg["image_dir"], a["image"]))
    }
    print(f"Số ảnh thiếu: {len(missing)}")
    assert not missing, f"Thiếu ảnh, ví dụ: {list(missing)[:5]}"

    # (2) Kiểm tra 1 mẫu đơn lẻ: __getitem__ + Resize/Normalize + <sos>/<eos>
    dataset = ImageCaptionDataset(cfg["image_dir"], annotations, vocab)
    img, cap = dataset[0]
    print("1 mẫu:", tuple(img.shape), cap.tolist())
    assert img.shape == (3, 224, 224)
    assert cap[0] == vocab.stoi["<sos>"] and cap[-1] == vocab.stoi["<eos>"]

    # (3) Chạy 10 batch qua DataLoader, đẩy lên GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=CollateFn(pad_idx=pad_idx),
    )

    for i, (images, captions) in enumerate(loader):
        if i == 10:
            break
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        if i == 0:
            print("Batch Images:", images.shape)
            print("Batch Captions:", captions.shape)

        # (4) Kiểm tra padding: câu dài nhất không bị đệm, phần sau câu chỉ toàn <pad>
        lengths = (captions != pad_idx).sum(dim=1)
        assert lengths.max() == captions.size(1), "max_seq_len phải bằng câu dài nhất batch"
        for row, L in zip(captions, lengths):
            assert (row[L:] == pad_idx).all(), "Phần đệm phải là <pad>=0"

        # (5) Theo dõi bộ nhớ GPU: phải ổn định, không tăng dần qua các batch
        mem = torch.cuda.memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
        print(f"batch {i}: captions {tuple(captions.shape)} | GPU mem {mem:.1f} MB")

    print("[PASS] DataLoader chạy 10 batch không lỗi")