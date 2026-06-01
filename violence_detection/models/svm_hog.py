import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

class SVMHOGModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.clf    = SVC(kernel='rbf', probability=True, C=10)

    def _extract(self, clips_np):
        feats = []
        for clip in clips_np:
            frame_feats = []
            for frame in clip:
                gray = frame.mean(0)
                f = hog(gray, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), feature_vector=True)
                frame_feats.append(f)
            feats.append(np.mean(frame_feats, axis=0))
        return np.array(feats)

    def fit(self, loader):
        X, y = [], []
        for clips, labels in loader:
            X.append(self._extract(clips.numpy()))
            y.extend(labels.numpy())
        X = self.scaler.fit_transform(np.vstack(X))
        self.clf.fit(X, y)
        print("  SVM OK")

    def predict_proba(self, loader):
        X, y = [], []
        for clips, labels in loader:
            X.append(self._extract(clips.numpy()))
            y.extend(labels.numpy())
        X = self.scaler.transform(np.vstack(X))
        return np.array(y), self.clf.predict_proba(X)[:, 1]