import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class TimeSformerModel(nn.Module):
    def __init__(self, num_classes=2, frames=8, img_size=112):
        super().__init__()
        
        # TimeSformer original necesita imágenes cuadradas grandes (224 o 256)
        # Como tus frames son 112x112, usamos ResNet + LSTM (más compatible)
        
        print("  Usando arquitectura: ResNet50 + LSTM (compatible con tamaño 112)")
        
        # Backbone ResNet50 para extraer características
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Remover clasificador original
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        
        # LSTM para procesar secuencia temporal
        self.lstm = nn.LSTM(2048, 512, batch_first=True, dropout=0.3, num_layers=2)
        
        # Clasificador final
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.use_ts = False
        print("  ✅ TimeSformer adaptado (ResNet50+LSTM)")
    
    def forward(self, x):
        # x shape: (batch, frames, channels, height, width)
        B, T, C, H, W = x.shape
        
        # Extraer características de cada frame
        x = x.view(B * T, C, H, W)
        features = self.feature_extractor(x)  # (B*T, 2048, 1, 1)
        features = features.view(B * T, -1)    # (B*T, 2048)
        features = features.view(B, T, 2048)   # (B, T, 2048)
        
        # Procesar temporalmente con LSTM
        lstm_out, _ = self.lstm(features)
        
        # Usar el último frame para clasificar
        out = lstm_out[:, -1, :]
        
        return self.classifier(out)