import torch, torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class TwoStreamCNNLSTM(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        rgb  = resnet18(weights=ResNet18_Weights.DEFAULT)
        flow = resnet18(weights=None)
        flow.conv1 = nn.Conv2d(2, 64, 7, stride=2, padding=3, bias=False)
        self.rgb_cnn  = nn.Sequential(*list(rgb.children())[:-1])
        self.flow_cnn = nn.Sequential(*list(flow.children())[:-1])
        self.lstm_r   = nn.LSTM(512, 128, batch_first=True)
        self.lstm_f   = nn.LSTM(512, 128, batch_first=True)
        self.fc       = nn.Linear(256, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        rgb  = x[:, :, :3]
        diff = rgb[:, 1:] - rgb[:, :-1]
        flow = diff[:, :, :2]
        pad  = torch.zeros(B, 1, 2, H, W, device=x.device)
        flow = torch.cat([flow, pad], dim=1)
        rf = self.rgb_cnn(rgb.reshape(B*T, 3, H, W)).squeeze(-1).squeeze(-1).view(B, T, 512)
        ff = self.flow_cnn(flow.reshape(B*T, 2, H, W)).squeeze(-1).squeeze(-1).view(B, T, 512)
        r, _ = self.lstm_r(rf)
        f, _ = self.lstm_f(ff)
        return self.fc(torch.cat([r[:, -1], f[:, -1]], dim=1))