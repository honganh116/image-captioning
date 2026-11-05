import torch
import torch.nn as nn
import torchvision.models as models

class CNNEncoder(nn.Module):
    def __init__(self, embed_dim: int = 512, fine_tune: bool = False):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Bỏ adaptive avg pool và full connected layer cuối
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        
        # Chiếu từ 2048 chiều của ResNet xuống embed_dim dùng chung
        self.linear = nn.Linear(resnet.fc.in_features, embed_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fine_tune(fine_tune)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, 224, 224)
        features = self.resnet(images)  # (B, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1)  # (B, 7, 7, 2048)
        features = features.view(features.size(0), -1, features.size(-1))  # (B, 49, 2048)
        features = self.dropout(self.relu(self.linear(features)))  # (B, 49, embed_dim)
        return features

    def fine_tune(self, fine_tune: bool = True):
        for param in self.resnet.parameters():
            param.requires_grad = False
        # Chỉ mở fine-tuning cho layer4 nếu được bật
        for c in list(self.resnet.children())[7:]:
            for param in c.parameters():
                param.requires_grad = fine_tune


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CNNEncoder(embed_dim=512, fine_tune=False).to(device)
    dummy_images = torch.randn(4, 3, 224, 224, device=device)
    features = encoder(dummy_images)
    print(f"Input shape : {dummy_images.shape}")
    print(f"Output shape: {features.shape}")
    assert features.shape == (4, 49, 512), f"Expected (4, 49, 512), got {features.shape}"
    print("Sanity check CNNEncoder passed!")
