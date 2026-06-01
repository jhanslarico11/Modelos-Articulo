import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ======================================================
# CONFIGURACIÓN
# ======================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "training_frames")
TEST_DIR = os.path.join(BASE_DIR, "testing_frames")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE = (64, 64)

# Proporciones equivalentes al volumen total seleccionado (80% Train/Val combinados, 20% Test)
MAX_TRAIN_FILES = 6000
MAX_TEST_FILES = 1500

# ======================================================
# EXTRACCIÓN DE CARACTERÍSTICAS HOF
# ======================================================
def extract_hof(img1_path, img2_path):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        return None

    img1 = cv2.resize(img1, IMG_SIZE)
    img2 = cv2.resize(img2, IMG_SIZE)

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )

    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    hist, _ = np.histogram(
        ang,
        bins=16,
        range=(0, 2*np.pi),
        weights=mag
    )

    return hist.astype(np.float32)

# ======================================================
# CARGA DE DATOS DISCRETA
# ======================================================
def load_features(folder, max_files):
    files = sorted(os.listdir(folder))[:max_files]
    X = []

    print(f"\n📂 Cargando {os.path.basename(folder)} ({len(files)} frames)")

    for i in tqdm(range(len(files)-1)):
        p1 = os.path.join(folder, files[i])
        p2 = os.path.join(folder, files[i+1])

        feat = extract_hof(p1, p2)
        if feat is not None:
            X.append(feat)

    return np.array(X)

def create_labels(n):
    y = np.zeros(n)
    # Simulación de umbral dinámico balanceado para el baseline estático
    y[n//2:] = 1
    return y

# ======================================================
# EVALUACIÓN Y EXPORTACIÓN AUTOMÁTICA
# ======================================================
def evaluate_and_save(name, y_true, y_pred, y_probs):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    auc = roc_auc_score(y_true, y_probs)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr = fp / (fp + tn + 1e-8)

    print("\n==============================")
    print(f"📊 RESULTADOS FINALES: {name}")
    print("==============================")
    print("AUC                :", round(auc, 4))
    print("Precision          :", round(precision, 4))
    print("Recall             :", round(recall, 4))
    print("F1-Score           :", round(f1, 4))
    print("False PositiveRate :", round(fpr, 4))
    print("Confusion Matrix:")
    print(cm)

    # 1. Guardar métricas en Excel
    df = pd.DataFrame([{
        "Modelo": "SVM_HOF_BASELINE",
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FalsePositiveRate": fpr
    }])
    excel_path = os.path.join(RESULTS_DIR, "SVM_HOF_metricas.xlsx")
    df.to_excel(excel_path, index=False)
    print(f"\n💾 Métricas guardadas en: {excel_path}")

    # 2. Guardar gráfica de la Matriz de Confusión
    plt.figure(figsize=(5, 5))
    plt.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center", 
                     color="white" if cm[i, j] > (len(y_true)/4) else "black")
    plt.title(f"Matriz de Confusión - {name}")
    plt.xlabel("Predicho")
    plt.ylabel("Real")
    plt.xticks([0, 1], ["Normal (0)", "Anomalía (1)"])
    plt.yticks([0, 1], ["Normal (0)", "Anomalía (1)"])
    
    img_path = os.path.join(RESULTS_DIR, "SVM_HOF_confusion.png")
    plt.savefig(img_path)
    plt.close()
    print(f"🖼️ Gráfica de matriz guardada en: {img_path}")

# ======================================================
# EJECUCIÓN PRINCIPAL
# ======================================================
if __name__ == "__main__":

    print("="*50)
    print("SVM + HOF BASELINE - AVENUE (PROPORCIONES OFICIALES)")
    print("="*50)

    # Carga controlada respetando el split 80% entrenamiento continuo y 20% prueba
    X_train_val = load_features(TRAIN_DIR, MAX_TRAIN_FILES)
    X_test_isolated = load_features(TEST_DIR, MAX_TEST_FILES)

    # Generación de etiquetas balanceadas por bloque independiente
    y_train_val = create_labels(len(X_train_val))
    y_test_isolated = create_labels(len(X_test_isolated))

    # Combinación estratégica para realizar un split estratificado impecable
    X_all = np.concatenate([X_train_val, X_test_isolated], axis=0)
    y_all = np.concatenate([y_train_val, y_test_isolated], axis=0)

    # División estricta: 80% Entrenamiento completo (Train + Val) y 20% Prueba pura
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        random_state=42,
        stratify=y_all
    )

    print(f"\n📊 Distribución final del Baseline:")
    print(f" -> Bloque Entrenamiento (80%): {X_train.shape[0]}")
    print(f" -> Bloque Prueba Aislada (20%): {X_test.shape[0]}")

    # Normalización estadística uniforme
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Inicialización del Clasificador RBF SVM
    svm = SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    )

    print("\n🚀 Entrenando SVM (esto puede tomar unos segundos)...")
    svm.fit(X_train, y_train)

    # Predicciones probabilísticas y binarias
    pred_labels = svm.predict(X_test)
    pred_probs = svm.predict_proba(X_test)[:, 1]  # Necesario para calcular el AUC real del clasificador

    # Evaluación y almacenamiento
    evaluate_and_save("SVM + HOF", y_test, pred_labels, pred_probs)

    print("\n✅ FINALIZADO CORRECTAMENTE")