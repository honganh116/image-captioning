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

        self._fine_tune = fine_tune
        self.fine_tune(fine_tune)

    def extract_spatial_features(self, images: torch.Tensor) -> torch.Tensor:
        """Trích xuất bản đồ đặc trưng không gian (B, 49, 2048) từ ResNet-50."""
        if not self._fine_tune:
            with torch.no_grad():
                features = self.resnet(images)  # (B, 2048, 7, 7)
        else:
            features = self.resnet(images)  # (B, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1)  # (B, 7, 7, 2048)
        return features.reshape(features.size(0), -1, features.size(-1))  # (B, 49, 2048)

    def project_features(self, spatial_features: torch.Tensor) -> torch.Tensor:
        """Chiếu đặc trưng (B, 49, 2048) xuống (B, 49, embed_dim) kèm ReLU & Dropout."""
        return self.dropout(self.relu(self.linear(spatial_features)))

    def forward(self, images_or_features: torch.Tensor) -> torch.Tensor:
        # Nhận ảnh RGB (B, 3, 224, 224) hoặc đặc trưng ResNet-50 đã cache (B, 49, 2048)
        if images_or_features.dim() == 4:
            spatial_features = self.extract_spatial_features(images_or_features)
        elif images_or_features.dim() == 3:
            spatial_features = images_or_features
        else:
            raise ValueError(f"Đầu vào CNNEncoder phải có 3 hoặc 4 chiều, nhận {images_or_features.shape}")
        return self.project_features(spatial_features)

    def fine_tune(self, fine_tune: bool = True):
        self._fine_tune = fine_tune
        for param in self.resnet.parameters():
            param.requires_grad = False

        if fine_tune:
            # Chỉ mở fine-tuning cho các tầng Conv trong layer4; giữ BatchNorm2d đóng băng
            # để tránh trôi running_mean/running_var khi huấn luyện với batch size vừa/nhỏ.
            for c in list(self.resnet.children())[7:]:
                for param in c.parameters():
                    param.requires_grad = True
            for m in self.resnet.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for param in m.parameters():
                        param.requires_grad = False
        else:
            self.resnet.eval()

    def train(self, mode: bool = True) -> "CNNEncoder":
        """
        Ghi đè train() để bảo đảm khi gọi encoder.train() (bật Dropout cho lớp linear),
        toàn bộ phần ResNet bị đóng băng và các tầng BatchNorm2d vẫn giữ ở chế độ eval().
        """
        super().train(mode)
        if not self._fine_tune:
            self.resnet.eval()
        else:
            for c in list(self.resnet.children())[:7]:
                c.eval()
            for m in self.resnet.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CNNEncoder(embed_dim=512, fine_tune=False).to(device)
    encoder.train()

    # Kiểm tra BatchNorm2d phải giữ nguyên eval() và không cập nhật running_mean/running_var
    first_bn = next(m for m in encoder.resnet.modules() if isinstance(m, nn.BatchNorm2d))
    mean_before = first_bn.running_mean.clone()
    var_before = first_bn.running_var.clone()

    dummy_images = torch.randn(4, 3, 224, 224, device=device) * 5.0 + 3.0
    features = encoder(dummy_images)

    assert encoder.dropout.training is True, "Dropout của encoder.linear phải bật ở chế độ train()"
    assert first_bn.training is False, "BatchNorm2d trong ResNet phải giữ ở chế độ eval()"
    assert torch.allclose(first_bn.running_mean, mean_before), "running_mean bị trôi khi train!"
    assert torch.allclose(first_bn.running_var, var_before), "running_var bị trôi khi train!"
    assert features.shape == (4, 49, 512), f"Expected (4, 49, 512), got {features.shape}"
    print(f"Input shape : {dummy_images.shape}")
    print(f"Output shape: {features.shape}")
    print("Sanity check CNNEncoder (BatchNorm frozen in eval) passed!")
