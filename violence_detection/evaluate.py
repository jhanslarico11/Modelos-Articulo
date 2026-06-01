import torch, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve)
from config import DEVICE

def evaluate_model(model, test_loader, model_name="", dataset_name=""):
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for clips, labels in test_loader:
            out   = model(clips.to(DEVICE))
            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            probs_all.extend(probs)
            labels_all.extend(labels.numpy())

    y  = np.array(labels_all)
    yp = np.array(probs_all)
    yc = (yp >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, yc).ravel()
    metrics = {
        "AUC":       round(roc_auc_score(y, yp), 4),
        "Precision": round(precision_score(y, yc, zero_division=0), 4),
        "Recall":    round(recall_score(y, yc, zero_division=0), 4),
        "F1":        round(f1_score(y, yc, zero_division=0), 4),
        "FPR":       round(fp/(fp+tn) if (fp+tn)>0 else 0, 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(confusion_matrix(y, yc), annot=True, fmt='d',
                cmap='Blues', ax=axes[0],
                xticklabels=['Normal', 'Violencia'],
                yticklabels=['Normal', 'Violencia'])
    axes[0].set_title(f'{model_name} | {dataset_name}')
    axes[0].set_ylabel('Real')
    axes[0].set_xlabel('Predicho')

    fpr_c, tpr_c, _ = roc_curve(y, yp)
    axes[1].plot(fpr_c, tpr_c, lw=2, label=f'AUC={metrics["AUC"]}')
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set_title(f'ROC — {model_name} | {dataset_name}')
    axes[1].set_xlabel('FPR')
    axes[1].set_ylabel('TPR')
    axes[1].legend()

    plt.tight_layout()
    fname = f"results/{model_name}_{dataset_name}.png".replace(" ", "_")
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"  Grafica guardada: {fname}")
    return metrics