"""Nonconformity scores: feature transform, kNN, Isolation Forest, autoencoder,
LightGBM closed-set classifier, MSP and energy."""

from __future__ import annotations

import inspect

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

import lightgbm as lgb
from scipy.special import logsumexp
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor


class BenignScaler:
    """sign(x)*log1p(|x|), then z-scores computed on benign training flows.

    A floor on the standard deviation stops near-constant benign features
    (for example rare TCP flags) from dominating distances.
    """

    def __init__(self, std_floor: float = 0.05):
        self.std_floor = std_floor

    @staticmethod
    def _log(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, x_benign: np.ndarray) -> "BenignScaler":
        z = self._log(x_benign.astype(np.float64))
        self.mu = z.mean(axis=0)
        self.sd = np.maximum(z.std(axis=0), self.std_floor)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((self._log(x.astype(np.float64)) - self.mu) / self.sd).astype(np.float32)


class KNNScore:
    """Mean Euclidean distance to the k nearest reference points (exact search)."""

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, ref: np.ndarray) -> "KNNScore":
        ref = np.ascontiguousarray(ref, dtype=np.float32)
        self.k_eff = min(self.k, len(ref))
        if faiss is not None:
            self.index = faiss.IndexFlatL2(ref.shape[1])
            self.index.add(ref)
        else:  # pragma: no cover
            from sklearn.neighbors import NearestNeighbors
            self.index = NearestNeighbors(n_neighbors=self.k_eff).fit(ref)
        return self

    def score(self, x: np.ndarray, batch: int = 65536) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(len(x), dtype=np.float64)
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            if faiss is not None:
                d2, _ = self.index.search(xb, self.k_eff)
                d = np.sqrt(np.maximum(d2, 0.0))
            else:  # pragma: no cover
                d, _ = self.index.kneighbors(xb)
            out[i:i + batch] = d.mean(axis=1)
        return out


class IForestScore:
    def __init__(self, seed: int, n_estimators: int = 200):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, ref: np.ndarray) -> "IForestScore":
        self.model.fit(ref)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x)  # larger = more anomalous


class AEScore:
    """Under-complete MLP autoencoder; score = mean squared reconstruction error."""

    def __init__(self, seed: int, hidden=(32, 12, 32), max_iter: int = 200):
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu",
                                  batch_size=256, learning_rate_init=1e-3,
                                  max_iter=max_iter, early_stopping=True,
                                  validation_fraction=0.1, n_iter_no_change=6,
                                  random_state=seed)

    def fit(self, ref: np.ndarray) -> "AEScore":
        self.model.fit(ref, ref)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        rec = self.model.predict(x)
        return np.mean((rec - x) ** 2, axis=1)


class ClosedSetLGBM:
    """Multi-class LightGBM over the known classes (raw features)."""

    def __init__(self, seed: int, n_estimators: int = 400, learning_rate: float = 0.1,
                 num_leaves: int = 63, n_jobs: int = 2, class_weight="balanced"):
        self.params = dict(objective="multiclass", n_estimators=n_estimators,
                           learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=20, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, class_weight=class_weight,
                           random_state=seed, n_jobs=n_jobs, verbose=-1)

    def fit(self, x, y, x_val, y_val) -> "ClosedSetLGBM":
        self.classes_ = np.unique(y)
        self.cidx = {c: i for i, c in enumerate(self.classes_)}
        yi = np.array([self.cidx[c] for c in y])
        yv = np.array([self.cidx[c] for c in y_val])
        self.model = lgb.LGBMClassifier(**self.params)
        cb = [lgb.early_stopping(30, verbose=False)]
        if "eval_X" in inspect.signature(self.model.fit).parameters:  # LightGBM >= 4.7
            self.model.fit(x, yi, eval_X=(x_val,), eval_y=(yv,), callbacks=cb)
        else:
            self.model.fit(x, yi, eval_set=[(x_val, yv)], callbacks=cb)
        self.best_iter = int(self.model.best_iteration_ or self.params["n_estimators"])
        return self

    def raw(self, x) -> np.ndarray:
        return self.model.predict(x, raw_score=True, num_iteration=self.best_iter)

    @staticmethod
    def softmax(raw: np.ndarray) -> np.ndarray:
        z = raw - raw.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def energy_score(raw: np.ndarray, T: float = 1.0) -> np.ndarray:
        """Negative free energy, T*logsumexp(f/T): larger = more in-distribution."""
        return T * logsumexp(raw / T, axis=1)
