import torch
import torch.nn as nn
from torchvision import models

class EfficientNetBiLSTM(nn.Module):
    def __init__(self, num_classes=7):  # misal 7 emosi
        super(EfficientNetBiLSTM, self).__init__()
        # Backbone EfficientNet
        self.efficientnet = models.efficientnet_b0(weights="IMAGENET1K_V1")
        in_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Identity()

        # Ganti nama -> sesuai checkpoint (bilstm, classifier)
        self.bilstm = nn.LSTM(
            in_features, 256, num_layers=2, batch_first=True, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 2, num_classes)
        )

    def forward(self, x):
        feat = self.efficientnet(x)       # feature extraction
        feat = feat.unsqueeze(1)          # (B, 1, F)
        out, _ = self.bilstm(feat)        # BiLSTM
        out = out[:, -1, :]               # ambil last hidden state
        out = self.classifier(out)        # classifier
        return out
