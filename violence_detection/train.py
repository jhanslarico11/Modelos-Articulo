import torch, torch.nn as nn
from config import *

def train_model(model, train_loader, epochs=EPOCHS,
                lr=LR, grad_accum=GRAD_ACCUM, model_name=""):
    model  = model.to(DEVICE)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    crit   = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        total = 0
        for step, (clips, labels) in enumerate(train_loader):
            clips, labels = clips.to(DEVICE), labels.to(DEVICE)
            try:
                with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                    loss = crit(model(clips), labels) / grad_accum
                scaler.scale(loss).backward()
                if (step + 1) % grad_accum == 0:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                total += loss.item() * grad_accum
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  OOM paso {step} — saltando")
        sched.step()
        torch.cuda.empty_cache()
        vram = torch.cuda.memory_allocated()/1e9 if DEVICE=="cuda" else 0
        print(f"  Epoch {epoch+1}/{epochs}  "
              f"Loss:{total/len(train_loader):.4f}  VRAM:{vram:.2f}GB")
    return model