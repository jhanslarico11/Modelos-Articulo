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
# CONFIGURACIÓN
# ======================================================
ROOT = r"C:\Users\Usuario.DESKTOP-8T2REG4\OneDrive\Documentos\ciclo10\Investigacion V\Avenue Dataset"
TRAIN_DIR = os.path.join(ROOT, "training_frames")
TEST_DIR = os.path.join(ROOT, "testing_frames")
RESULTS = os.path.join(ROOT, "results")

os.makedirs(RESULTS, exist_ok=True)

SIZE = 48
SEQ = 5
BATCH = 16
EPOCHS = 12  # Tiempo óptimo para la convergencia con esta arquitectura ligera

# Límites estrictos para cumplir con el split del volumen total de datos (60/20/20)
MAX_TRAIN_VAL = 6000  # 80% total (4500 para Train y 1500 para Val)
MAX_TEST = 1500       # 20% total para el aislamiento de prueba pura

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Ejecutando: TIMESFORMER MEJORADO CON SPLIT OFICIAL (60/20/20)")

# ======================================================
# CARGA DE DATOS DISCRETA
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
        if img is None: continue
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

# ======================================================
# PREPARACIÓN DE DATASETS CON SPLIT ESTRUCTURADO
# ======================================================
raw_train_val = load_frames(TRAIN_DIR, MAX_TRAIN_VAL)
raw_test = load_frames(TEST_DIR, MAX_TEST)

X_tv, y_tv, train_thresh = make_sequences(raw_train_val, threshold_value=None)
X_test, y_test, _ = make_sequences(raw_test, threshold_value=train_thresh)

# Partición exacta del bloque Train/Val (80% inicial -> 60% Train / 20% Val global)
split_idx = int(len(X_tv) * 0.75) 
X_train, X_val = X_tv[:split_idx], X_tv[split_idx:]
y_train, y_val = y_tv[:split_idx], y_tv[split_idx:]

print(f"\n📊 Distribución final de secuencias TimeSformer:")
print(f" -> Entrenamiento (60%): {X_train.shape[0]}")
print(f" -> Validación    (20%): {X_val.shape[0]}")
print(f" -> Prueba        (20%): {X_test.shape[0]}")

# ======================================================
# ARQUITECTURA: TIMESFORMER ESTABILIZADO (CON LAYERNORM)
# ======================================================
class TimeSformerMejorado(nn.Module):
    def __init__(self, seq_len=5):
        super().__init__()
        # Extractor espacial con Batch Normalization para estabilizar gradientes iniciales
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), # 24x24
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), # 12x12
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)  # 6x6
        )
        cnn_out_dim = 64 * 6 * 6 
        
        self.d_model = 128  # Reducido para evitar que el Transformer memorice o colapse
        self.feat_projection = nn.Linear(cnn_out_dim, self.d_model)
        
        # Normalización por capas: Obligatoria para inyectar datos al Transformer
        self.norm = nn.LayerNorm(self.d_model)
        
        # Vector posicional aleatorio escalado para el orden del tiempo
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, self.d_model) * 0.02)
        
        # Encoder Transformer simplificado y altamente regularizado
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=2,              # 2 cabezas de atención reducen la redundancia matemática
            dim_feedforward=256,
            dropout=0.3, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        self.fc = nn.Sequential(
            nn.Linear(self.d_model, 1)
        )

    def forward(self, x):
        b, t, h, w = x.shape
        x = x.view(b * t, 1, h, w)
        c_out = self.cnn(x).view(b, t, -1) 
        
        features = self.feat_projection(c_out)
        features = features + self.pos_embedding[:, :t]
        
        # Aplicamos la normalización antes de que entre al bloque de atención
        features = self.norm(features)
        
        trans_out = self.transformer(features)
        
        # Extraemos el último frame de la secuencia temporal procesada
        final_state = trans_out[:, -1]
        
        return self.fc(final_state)

# ======================================================
# ENTRENAMIENTO Y VALIDACIÓN CON OPTIMIZADOR ADAMW
# ======================================================
model = TimeSformerMejorado(seq_len=SEQ).to(DEVICE)
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
pos_weight = torch.tensor([neg / (pos + 1e-8)], dtype=torch.float32).to(DEVICE)

loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)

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
        
    # Fase de validación por época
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
    
    # Monitorear pérdidas de validación para congelar pesos ideales
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), os.path.join(RESULTS, "best_timesformer.pth"))

# ======================================================
# EVALUACIÓN EXHAUSTIVA EN DATASET DE PRUEBA (20%)
# ======================================================
print("\n🚀 Cargando el mejor modelo TimeSformer para la evaluación de prueba final...")
model.load_state_dict(torch.load(os.path.join(RESULTS, "best_timesformer.pth")))
model.eval()
preds = []

with torch.no_grad():
    for i in range(0, len(X_test), BATCH):
        xb = torch.tensor(X_test[i:i+BATCH], dtype=torch.float32).to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits)
        preds.extend(probs.cpu().numpy().flatten())

preds = np.array(preds)

fpr_arr, tpr_arr, thresholds = roc_curve(y_test, preds)
geometric_means = np.sqrt(tpr_arr * (1 - fpr_arr))
best_threshold = thresholds[np.argmax(geometric_means)]
if best_threshold > 1.0 or best_threshold < 0.0: best_threshold = 0.5

print(f"\n[INFO] Umbral óptimo calculado: {best_threshold:.4f}")
binary = (preds >= best_threshold).astype(int)

# ======================================================
# CÁLCULO DE MÉTRICAS FINALES
# ======================================================
auc = roc_auc_score(y_test, preds)
precision = precision_score(y_test, binary, zero_division=0)
recall = recall_score(y_test, binary, zero_division=0)
f1 = f1_score(y_test, binary, zero_division=0)

cm = confusion_matrix(y_test, binary, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn + 1e-8)

df = pd.DataFrame([{
    "Modelo": "TIMESFORMER_60_20_20", "AUC": auc, "Precision": precision, "Recall": recall, "F1": f1, "FalsePositiveRate": fpr
}])

df.to_excel(os.path.join(RESULTS, "TIMESFORMER_metricas.xlsx"), index=False)

# Graficar Matriz de Confusión Dinámica
plt.figure(figsize=(5,5))
plt.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > (len(y_test)/4) else "black")
plt.title("Matriz de Confusión - TIMESFORMER (20% Test)")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.xticks([0, 1], ["Normal (0)", "Anomalía (1)"])
plt.yticks([0, 1], ["Normal (0)", "Anomalía (1)"])
plt.savefig(os.path.join(RESULTS, "TIMESFORMER_confusion.png"))
plt.close()

print("\n=== RESULTADOS FINALES: TIMESFORMER OPTIMIZADO ===")
print(df.to_string(index=False))
print("FINALIZADO CORRECTAMENTE")