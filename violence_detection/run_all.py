import os, torch, pandas as pd
os.makedirs("results", exist_ok=True)

from config import DATASETS, DEVICE
from datasets.video_dataset   import get_loaders
from models.svm_hog           import SVMHOGModel
from models.cnn_lstm          import CNNLSTMModel
from models.autoencoder       import AEClassifier
from models.two_stream        import TwoStreamCNNLSTM
from models.timesformer_model import TimeSformerModel
from train    import train_model
from evaluate import evaluate_model
import numpy as np
from sklearn.metrics import (roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

DEEP_MODELS = {
    "CNN+LSTM":    CNNLSTMModel,
    "AE+Clasif":   AEClassifier,
    "Two-Stream":  TwoStreamCNNLSTM,
    "TimeSformer": TimeSformerModel,
}

results = []

for ds_name, cfg in DATASETS.items():
    try:
        train_loader, test_loader = get_loaders(ds_name, cfg)
    except RuntimeError as e:
        print(f"SKIP {ds_name}: {e}")
        continue

    print(f"\n{'='*60}\n  DATASET: {ds_name}\n{'='*60}")

    # 1. SVM+HOG
    print("\n[1/5] SVM+HOG...")
    try:
        svm = SVMHOGModel()
        svm.fit(train_loader)
        y, yp = svm.predict_proba(test_loader)
        yc = (yp >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yc).ravel()
        m = {"Modelo": "SVM+HOG", "Dataset": ds_name,
             "AUC":       round(roc_auc_score(y, yp), 4),
             "Precision": round(precision_score(y, yc, zero_division=0), 4),
             "Recall":    round(recall_score(y, yc, zero_division=0), 4),
             "F1":        round(f1_score(y, yc, zero_division=0), 4),
             "FPR":       round(fp/(fp+tn) if (fp+tn)>0 else 0, 4)}
        results.append(m)
        print(f"  {m}")
    except Exception as e:
        print(f"  ERROR SVM: {e}")

    # 2-5. Deep learning
    for i, (name, ModelClass) in enumerate(DEEP_MODELS.items(), 2):
        print(f"\n[{i}/5] {name}...")
        try:
            model   = ModelClass()
            trained = train_model(model, train_loader, model_name=name)
            torch.save(trained.state_dict(),
                       f"results/{name}_{ds_name}.pt".replace(" ", "_"))
            m = evaluate_model(trained, test_loader, name, ds_name)
            results.append({"Modelo": name, "Dataset": ds_name, **m})
            print(f"  {m}")
            del trained
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR {name}: {e}")
            torch.cuda.empty_cache()

# Tabla final
df = pd.DataFrame(results)
print("\n" + "="*60)
print("RESULTADOS FINALES")
print("="*60)
print(df.to_string(index=False))
df.to_csv("results/resultados_finales.csv",    index=False)
df.to_excel("results/resultados_finales.xlsx", index=False)
print("\nListo. Revisa la carpeta results/")