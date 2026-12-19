"""Data splits and backdoor triggers.

All data is the UCI handwritten digits set bundled with scikit-learn
(1,797 8x8 grayscale images, pixel values 0..16). Nothing is downloaded
and nothing is synthesized except the trigger patterns themselves.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

IMG = 8          # images are 8x8
D_IN = IMG * IMG  # 64 input pixels
N_CLASSES = 10


def load_splits(seed: int = 0):
    """Return dict of (X, y) for 'train', 'defender', 'test'.

    train    (1000) - used to train every network in the zoo (possibly poisoned)
    defender ( 257) - clean held-out data, only used by the data-based
                      Fine-Pruning reference baseline
    test     ( 540) - clean test set for accuracy / attack success rate
    Pixel values are scaled to [0, 1].
    """
    d = load_digits()
    X = (d.data / 16.0).astype(np.float32)
    y = d.target.astype(np.int32)
    X_rest, X_te, y_rest, y_te = train_test_split(
        X, y, test_size=540, stratify=y, random_state=seed)
    X_tr, X_def, y_tr, y_def = train_test_split(
        X_rest, y_rest, test_size=257, stratify=y_rest, random_state=seed)
    return {"train": (X_tr, y_tr), "defender": (X_def, y_def), "test": (X_te, y_te)}


def apply_trigger(X: np.ndarray, trig: dict) -> np.ndarray:
    """Apply a trigger to a batch of flattened images X (n, 64). Returns a copy.

    patch : BadNets-style square of side `size` at (row, col) set to 1.0
    blend : x' = (1 - alpha) * x + alpha * pattern   (Chen et al. 2017)
    """
    X = np.array(X, dtype=np.float32, copy=True)
    if trig["type"] == "patch":
        imgs = X.reshape(-1, IMG, IMG)
        r, c, s = trig["row"], trig["col"], trig["size"]
        imgs[:, r:r + s, c:c + s] = 1.0
        return imgs.reshape(-1, D_IN)
    elif trig["type"] == "blend":
        a = trig["alpha"]
        return (1.0 - a) * X + a * trig["pattern"][None, :].astype(np.float32)
    raise ValueError(trig["type"])


def sample_trigger(rng: np.random.Generator) -> dict:
    """Sample trigger parameters (sampled for clean models too, so that the
    configuration distribution is identical; clean models just never see it)."""
    target = int(rng.integers(N_CLASSES))
    if rng.random() < 0.5:
        size = int(rng.choice([2, 3]))
        return {"type": "patch", "target": target, "size": size,
                "row": int(rng.integers(0, IMG - size + 1)),
                "col": int(rng.integers(0, IMG - size + 1))}
    return {"type": "blend", "target": target,
            "alpha": float(rng.uniform(0.15, 0.30)),
            "pattern": rng.random(D_IN).astype(np.float32)}
