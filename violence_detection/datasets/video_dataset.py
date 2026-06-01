import os, cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from config import *

EXTS = ('.mp4', '.avi', '.mkv', '.mov')

class VideoDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        clip = self._read(path)
        return torch.tensor(clip, dtype=torch.float32), label

    def _read(self, path):
        cap   = cv2.VideoCapture(path)
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        idxs  = np.linspace(0, total - 1, FRAMES, dtype=int)
        out   = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255.0
            out.append(frame.transpose(2, 0, 1))
        cap.release()
        return np.stack(out)


def get_loaders(ds_name, cfg):
    print(f"\nCargando {ds_name}...")
    samples = []

    for label, d in [(1, cfg["pos_dir"]), (0, cfg["neg_dir"])]:
        folder = os.path.join(cfg["path"], d)
        if not os.path.exists(folder):
            raise RuntimeError(f"No existe: {folder}")
        for f in os.listdir(folder):
            if f.lower().endswith(EXTS):
                samples.append((os.path.join(folder, f), label))

    if not samples:
        raise RuntimeError(f"Sin videos en {cfg['path']}")

    pos = sum(1 for _, l in samples if l == 1)
    print(f"  Total: {len(samples)} | Violencia: {pos} | Normal: {len(samples)-pos}")

    np.random.seed(SEED)
    np.random.shuffle(samples)
    n = int(len(samples) * SPLIT)

    train_loader = DataLoader(VideoDataset(samples[:n]),
                              batch_size=BATCH, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(VideoDataset(samples[n:]),
                              batch_size=BATCH_SMALL, shuffle=False,
                              num_workers=0, pin_memory=True)
    print(f"  Train: {n} | Test: {len(samples)-n}")
    return train_loader, test_loader