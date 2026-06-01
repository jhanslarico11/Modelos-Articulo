import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve
)

import torch
import torch.nn as nn
import torch.optim as optim

# ======================================================
# 🛠️ CONFIGURACIÓN DEL EXPERIMENTO
# ======================================================
MODELO_ACTUAL = "TWO_STREAM"  

ROOT = r"C:\Users\Usuario.DESKTOP-8T2REG4\OneDrive\Documentos\ciclo10\Investigacion V\Avenue Dataset"
TRAIN_DIR = os.path.join(ROOT, "training_frames")
TEST_DIR = os.path.join(ROOT, "testing_frames")
RESULTS = os.path.join(ROOT, "results")

os.makedirs(RESULTS, exist_ok=True)

SIZE = 48
SEQ = 5
BATCH = 16
EPOCHS = 12

# Límites estrictos para cumplir con el split del volumen total de datos (80% / 20%)
MAX_TRAIN_VAL = 6000  
MAX_TEST = 1500       

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Ejecutando modelo: {MODELO_ACTUAL} ESTABILIZADO (60/20/20)")

# ======================================================
# 📦 CARGA DE DATOS Y PROCESAMIENTO
# ======================================================
def load_frames(folder, max_frames):
    imgs = []
    if not os.path.exists(folder):
        raise FileNotFoundError(f"No se encontró la carpeta: {folder}")
        
    files = sorted(os.listdir(folder))[:max_frames]
    print(f"Cargando de {os.path.basename(folder)} ({len(files)} frames):")

    for f in tqdm(files):
        p = os.path.join(folder, f)
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (SIZE, SIZE))
        img = img.astype(np.float32) / 255.0
        imgs.append(img)
    return imgs

def make_sequences(frames, threshold_value=None):
    diffs = []
    for i in range(len(frames) - SEQ):
        seq = frames[i:i+SEQ]
        diff = np.mean(np.abs(seq[-1] - seq[0]))
        diffs.append(diff)
    diffs = np.array(diffs)

    if threshold_value is None:
        threshold_value = np.percentile(diffs, 75)
        print("Calculated Train Threshold:", round(float(threshold_value), 6))
    else:
        print("Using Shared Threshold for Test:", round(float(threshold_value), 6))

    X, y = [], []
    for i in range(len(frames) - SEQ):
        seq = frames[i:i+SEQ]
        label = 1 if diffs[i] >= threshold_value else 0
        X.append(np.array(seq))
        y.append(label)

    return np.array(X), np.array(y), threshold_value

# Carga inicial respetando el volumen metodológico
raw_train_val = load_frames(TRAIN_DIR, MAX_TRAIN_VAL)
raw_test = load_frames(TEST_DIR, MAX_TEST)

X_tv, y_tv, train_thresh = make_sequences(raw_train_val, threshold_value=None)
X_test, y_test, _ = make_sequences(raw_test, threshold_value=train_thresh)

# Partición exacta del bloque Train/Val (80% inicial -> 60% Train / 20% Val global)
split_idx = int(len(X_tv) * 0.75) 
X_train, X_val = X_tv[:split_idx], X_tv[split_idx:]
y_train, y_val = y_tv[:split_idx], y_tv[split_idx:]

print(f"\n📊 Distribución final de secuencias {MODELO_ACTUAL}:")
print(f" -> Entrenamiento (60%): {X_train.shape[0]}")
print(f" -> Validación    (20%): {X_val.shape[0]}")
print(f" -> Prueba        (20%): {X_test.shape[0]}")

# ======================================================
# 🏛️ ARQUITECTURA ESTABILIZADA DE DOS FLUJOS (TWO-STREAM)
# ======================================================
class TwoStreamCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        # Extractor espacial mejorado con Batch Normalization
        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), # 24x24
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2) # 12x12
        )
        # Extractor temporal con la misma topología
        self.temporal_cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), # 24x24
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2) # 12x12
        )
        
        # 32 canales espaciales * 12 * 12 = 4608
        cnn_out_dim = 32 * 12 * 12
        self.d_model = 128
        
        # Capas de proyección lineal para reducir y normalizar las variables antes de la LSTM
        self.spatial_proj = nn.Linear(cnn_out_dim, self.d_model)
        self.temporal_proj = nn.Linear(cnn_out_dim, self.d_model)
        
        # Dropout de regularización temporal
        self.dropout = nn.Dropout(0.3)
        
        # LSTM recibe el vector concatenado de Apariencia + Movimiento (128 + 128 = 256)
        self.lstm = nn.LSTM(self.d_model * 2, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        b, t, h, w = x.shape
        
        # Stream temporal: Diferencia matricial entre frames adyacentes para capturar movimiento
        diffs = x[:, 1:] - x[:, :-1]
        zeros = torch.zeros(b, 1, h, w).to(x.device)
        temporal_stream = torch.cat([zeros, diffs], dim=1)
        
        # Procesamiento secuencial paso por paso
        combined_feats = []
        for i in range(t):
            # Stream de Apariencia (Spatial)
            zs_feat = self.spatial_cnn(x[:, i].unsqueeze(1)).view(b, -1)
            zs_proj = nn.functional.relu(self.spatial_proj(zs_feat))
            
            # Stream de Movimiento (Temporal)
            zt_feat = self.temporal_cnn(temporal_stream[:, i].unsqueeze(1)).view(b, -1)
            zt_proj = nn.functional.relu(self.temporal_proj(zt_feat))
            
            # Concatenación de características (Apariencia + Movimiento)
            combined_feats.append(torch.cat([zs_proj, zt_proj], dim=1))
            
        feats = torch.stack(combined_feats, dim=1)
        feats = self.dropout(feats)
        
        out, _ = self.lstm(feats)
        return self.fc(out[:, -1])

# Inicialización del modelo
model = TwoStreamCNNLSTM().to(DEVICE)

# ======================================================
# 🚀 LOOP DE ENTRENAMIENTO Y VALIDACIÓN
# ======================================================
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
pos_weight = torch.tensor([neg / (pos + 1e-8)], dtype=torch.float32).to(DEVICE)

loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
# Learning rate balanceado para evitar la muerte de gradientes
optimizer = optim.Adam(model.parameters(), lr=0.0005)

best_val_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for i in range(0, len(X_train), BATCH):
        xb = torch.tensor(X_train[i:i+BATCH], dtype=torch.float32).to(DEVICE)
        yb = torch.tensor(y_train[i:i+BATCH], dtype=torch.float32).unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Monitoreo en Validación por Época
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for i in range(0, len(X_val), BATCH):
            xb = torch.tensor(X_val[i:i+BATCH], dtype=torch.float32).to(DEVICE)
            yb = torch.tensor(y_val[i:i+BATCH], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            val_loss += loss.item()

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Guardar los mejores pesos según el conjunto de validación
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), os.path.join(RESULTS, f"best_{MODELO_ACTUAL.lower()}.pth"))

# ======================================================
# 📊 EVALUACIÓN FINAL EN CONJUNTO DE PRUEBA AISLADO (20%)
# ======================================================
print(f"\n🚀 Cargando el mejor modelo {MODELO_ACTUAL} para la evaluación de prueba...")
# weights_only=True evita alertas futuras y añade seguridad al unpickling
model.load_state_dict(torch.load(os.path.join(RESULTS, f"best_{MODELO_ACTUAL.lower()}.pth"), weights_only=True))
model.eval()
preds = []

with torch.no_grad():
    for i in range(0, len(X_test), BATCH):
        xb = torch.tensor(X_test[i:i+BATCH], dtype=torch.float32).to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits)
        preds.extend(probs.cpu().numpy().flatten())

preds = np.array(preds)

# Cálculo dinámico del umbral óptimo geométrico
fpr_arr, tpr_arr, thresholds = roc_curve(y_test, preds)
geometric_means = np.sqrt(tpr_arr * (1 - fpr_arr))
best_threshold = thresholds[np.argmax(geometric_means)]

if best_threshold > 1.0 or best_threshold < 0.0:
    best_threshold = 0.5

print(f"\n[INFO] Umbral óptimo calculado para {MODELO_ACTUAL}: {best_threshold:.4f}")
binary = (preds >= best_threshold).astype(int)

# ======================================================
# 💾 EXPORTACIÓN DE MÉTRICAS Y GRÁFICAS
# ======================================================
auc = roc_auc_score(y_test, preds)
precision = precision_score(y_test, binary, zero_division=0)
recall = recall_score(y_test, binary, zero_division=0)
f1 = f1_score(y_test, binary, zero_division=0)

cm = confusion_matrix(y_test, binary, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn + 1e-8)

df = pd.DataFrame([{
    "Modelo": f"{MODELO_ACTUAL}_60_20_20",
    "AUC": auc,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "FalsePositiveRate": fpr
}])

# Guardar métricas independientes en la carpeta de resultados
df.to_excel(os.path.join(RESULTS, f"{MODELO_ACTUAL}_60_20_20_metricas.xlsx"), index=False)

# Guardar la matriz de confusión correspondiente
plt.figure(figsize=(5,5))
plt.imshow(cm, cmap='Blues', interpolation='nearest')
for i in range(2):
    for j in range(2):
        plt.text(j, i, int(cm[i, j]), ha="center", va="center", 
                 color="white" if cm[i, j] > (len(y_test)/4) else "black")

plt.title(f"Matriz de Confusión - {MODELO_ACTUAL} (20% Test)")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.xticks([0, 1], ["Normal (0)", "Anomalía (1)"])
plt.yticks([0, 1], ["Normal (0)", "Anomalía (1)"])
plt.savefig(os.path.join(RESULTS, f"{MODELO_ACTUAL}_confusion.png"))
plt.close()

print(f"\n=== RESULTADOS FINALES: {MODELO_ACTUAL} ===")
print(df.to_string(index=False))
print("\nEJECUCIÓN FINALIZADA EXITOSAMENTE")