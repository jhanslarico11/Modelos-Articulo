import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class CNNLSTMModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn  = nn.Sequential(*list(cnn.children())[:-1])
        self.lstm = nn.LSTM(512, 256, 2, batch_first=True, dropout=0.3)
        self.fc   = nn.Linear(256, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        f = self.cnn(x.view(B*T, C, H, W)).squeeze(-1).squeeze(-1)
        out, _ = self.lstm(f.view(B, T, 512))
        return self.fc(out[:, -1])