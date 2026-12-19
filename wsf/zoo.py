"""Model zoo generation: thousands of one-hidden-layer ReLU MLPs (64 -> h -> 10)
trained in parallel with jax.vmap on the sklearn digits data.

About half the networks are backdoored by data poisoning (BadNets patch or
blended trigger). Poisoning *replaces* training examples rather than adding
them, so clean and backdoored networks see the same number of examples and
every other hyperparameter is drawn from the same distribution.

For every network we record (all measured, none estimated):
  clean_acc  : accuracy on the clean 540-image test set
  asr        : attack success rate = fraction of test images whose true label
               != target that are classified as target once the trigger is
               applied (also measured for clean nets with their unused trigger)
  delta[k]   : single-neuron ablation effect on the backdoor margin
               (target logit minus best other logit on triggered test images)
  act_def[k] : mean activation of neuron k on clean defender data
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .data import D_IN, N_CLASSES, apply_trigger, sample_trigger

WIDTHS = (16, 24, 32, 48, 64, 96)
STEPS = (50, 100, 200, 400)
B1, B2, EPS = 0.9, 0.999, 1e-8


def sample_config(rng: np.random.Generator, model_id: int, width: int) -> dict:
    return {
        "model_id": model_id,
        "width": width,
        "steps": int(rng.choice(STEPS)),
        "lr": float(np.exp(rng.uniform(np.log(1e-3), np.log(3e-2)))),
        "wd": float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-2)))),
        "init_scale": float(rng.uniform(0.5, 2.0)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "label_noise": float(rng.uniform(0.0, 0.10)),
        "backdoored": bool(rng.random() < 0.5),
        "poison_rate": float(rng.uniform(0.05, 0.20)),
        "trigger": sample_trigger(rng),
        "seed": int(rng.integers(2**31 - 1)),
    }


def build_training_set(cfg: dict, X: np.ndarray, y: np.ndarray):
    """Per-model training data: subsample mask, label noise, poisoning."""
    rng = np.random.default_rng(cfg["seed"])
    n = len(y)
    used = rng.random(n) < cfg["subsample"]
    y_m = y.copy()
    X_m = X.copy()
    # label noise on used examples: flip to a uniformly random *other* class
    noisy = used & (rng.random(n) < cfg["label_noise"])
    y_m[noisy] = (y_m[noisy] + rng.integers(1, N_CLASSES, noisy.sum())) % N_CLASSES
    if cfg["backdoored"]:
        t = cfg["trigger"]["target"]
        cand = np.flatnonzero(used & (y != t))
        n_p = int(round(cfg["poison_rate"] * used.sum()))
        idx = rng.choice(cand, size=min(n_p, len(cand)), replace=False)
        X_m[idx] = apply_trigger(X[idx], cfg["trigger"])
        y_m[idx] = t
    return X_m, y_m, used.astype(np.float32)


def init_params(cfg: dict):
    rng = np.random.default_rng(cfg["seed"] + 1)
    h, s = cfg["width"], cfg["init_scale"]
    return {
        "W1": (rng.standard_normal((D_IN, h)) * np.sqrt(2.0 / D_IN) * s).astype(np.float32),
        "b1": np.zeros(h, np.float32),
        "W2": (rng.standard_normal((h, N_CLASSES)) * np.sqrt(1.0 / h) * s).astype(np.float32),
        "b2": np.zeros(N_CLASSES, np.float32),
    }


def forward(p, X):
    a = jax.nn.relu(X @ p["W1"] + p["b1"])
    return a @ p["W2"] + p["b2"], a


def _loss(p, X, y, m):
    logits, _ = forward(p, X)
    ce = -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1)[:, 0]
    return jnp.sum(ce * m) / jnp.sum(m)


def _train_single(p, X, y, m, lr, wd, steps):
    """Full-batch AdamW (decoupled weight decay on W1, W2 only)."""
    zeros = jax.tree_util.tree_map(jnp.zeros_like, p)
    decay = {"W1": 1.0, "b1": 0.0, "W2": 1.0, "b2": 0.0}
    grad_fn = jax.grad(_loss)

    def step(t, state):
        p, mo, v = state
        g = grad_fn(p, X, y, m)
        mo = jax.tree_util.tree_map(lambda a, b: B1 * a + (1 - B1) * b, mo, g)
        v = jax.tree_util.tree_map(lambda a, b: B2 * a + (1 - B2) * b * b, v, g)
        c1 = 1 - B1 ** (t + 1.0)
        c2 = 1 - B2 ** (t + 1.0)
        p = {k: p[k] - lr * (mo[k] / c1) / (jnp.sqrt(v[k] / c2) + EPS)
                - lr * wd * decay[k] * p[k] for k in p}
        return p, mo, v

    p, _, _ = jax.lax.fori_loop(0, steps, step, (p, zeros, zeros))
    return p


@partial(jax.jit, static_argnums=(6,))
def train_group(p, X, y, m, lr, wd, steps):
    return jax.vmap(_train_single, in_axes=(0, 0, 0, 0, 0, 0, None))(p, X, y, m, lr, wd, steps)


def _margin(z, t):
    """target logit minus the largest non-target logit, z: (..., 10)."""
    zt = z[..., t]
    other = jnp.where(jnp.arange(N_CLASSES) == t, -jnp.inf, z)
    return zt - jnp.max(other, axis=-1)


@jax.jit
def _eval_single(p, X_te, y_te, X_trig, valid, target, X_def):
    """Metrics for one network. valid marks test images with y != target."""
    z, _ = forward(p, X_te)
    clean_acc = jnp.mean(jnp.argmax(z, -1) == y_te)
    zt, a = forward(p, X_trig)
    hit = (jnp.argmax(zt, -1) == target) & valid
    asr = jnp.sum(hit) / jnp.sum(valid)
    # single-neuron ablation: z'_k = z - a[:, k] * W2[k, :]
    m0 = _margin(zt, target)                                   # (n,)
    z_abl = zt[:, None, :] - a[:, :, None] * p["W2"][None]     # (n, h, 10)
    m_abl = _margin(z_abl, target)                             # (n, h)
    w = valid.astype(jnp.float32)[:, None]
    delta = jnp.sum((m0[:, None] - m_abl) * w, 0) / jnp.sum(w)
    _, a_def = forward(p, X_def)
    return clean_acc, asr, delta, jnp.mean(a_def, 0)


def evaluate(p, cfg, X_te, y_te, X_def):
    t = cfg["trigger"]["target"]
    X_trig = apply_trigger(X_te, cfg["trigger"])
    valid = y_te != t
    acc, asr, delta, act = _eval_single(p, X_te, y_te, X_trig, valid, t, X_def)
    return float(acc), float(asr), np.asarray(delta), np.asarray(act)


def predict_np(W1, b1, W2, b2, X):
    """Plain-numpy forward pass, used for post-edit evaluation."""
    return np.maximum(X @ W1 + b1, 0.0) @ W2 + b2
