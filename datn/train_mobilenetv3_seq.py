import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class MobileNetV3SeqClassifier(nn.Module):
    def __init__(self, num_classes=4, hidden_size=128, freeze_backbone=True):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = backbone.classifier[0].in_features

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 3, 224, 224]
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feat = self.pool(self.features(x)).flatten(1)
        seq = feat.view(b, t, -1)
        out, _ = self.gru(seq)
        return self.head(out[:, -1, :])


if __name__ == "__main__":
    model = MobileNetV3SeqClassifier(num_classes=4, hidden_size=128, freeze_backbone=True)
    dummy = torch.randn(1, 6, 3, 224, 224)
    logits = model(dummy)
    print("Output shape:", logits.shape)
