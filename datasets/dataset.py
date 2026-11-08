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