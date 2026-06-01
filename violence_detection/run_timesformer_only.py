import os
import torch
import pandas as pd
os.makedirs("results", exist_ok=True)

from config import DATASETS, DEVICE
from datasets.video_dataset import get_loaders
from models.timesformer_model import TimeSformerModel
from train import train_model
from evaluate import evaluate_model

print(f"Usando: {DEVICE}")
print("="*60)
print("EJECUTANDO SOLO TIMESFORMER")
print("="*60)

results = []

for ds_name, cfg in DATASETS.items():
    try:
        train_loader, test_loader = get_loaders(ds_name, cfg)
    except RuntimeError as e:
        print(f"SKIP {ds_name}: {e}")
        continue

    print(f"\n{'='*60}\n  DATASET: {ds_name}\n{'='*60}")

    print("\n[1/1] TimeSformer...")
    try:
        model = TimeSformerModel()
        trained = train_model(model, train_loader, model_name="TimeSformer")
        torch.save(trained.state_dict(), f"results/TimeSformer_{ds_name}.pt".replace(" ", "_"))
        m = evaluate_model(trained, test_loader, "TimeSformer", ds_name)
        results.append({"Modelo": "TimeSformer", "Dataset": ds_name, **m})
        print(f"  ✅ {m}")
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

# Resultados
if results:
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("RESULTADO TIMESFORMER")
    print("="*60)
    print(df.to_string(index=False))
    df.to_csv("results/timesformer_resultado.csv", index=False)
    print("\n✅ Guardado en results/timesformer_resultado.csv")
else:
    print("\n❌ No se obtuvo resultado")