import torch, os

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SEED        = 42
IMG_SIZE    = 112
FRAMES      = 8
BATCH       = 8
BATCH_SMALL = 4
GRAD_ACCUM  = 2
EPOCHS      = 20
LR          = 1e-4
SPLIT       = 0.8

BASE = r"C:\Users\Usuario.DESKTOP-8T2REG4\OneDrive\Documentos\ciclo10\Investigacion V\violence_detection\data"

DATASETS = {
    "RealViolence": {
        "type":    "folder",
        "path":    os.path.join(BASE, "Real Life Violence Dataset"),
        "pos_dir": "Violence",
        "neg_dir": "NonViolence",
    },
}

print(f"Usando: {DEVICE}")