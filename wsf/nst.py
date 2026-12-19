"""Meta-networks that read raw weights, written in plain JAX.

NeuronSetTransformer (ours)
  Each hidden neuron k of a 64-h-10 MLP becomes one token
      [W1[:, k] (64), b1[k] (1), W2[k, :] (10)]
  Tokens go through a Transformer encoder with NO positional encoding, so the
  per-neuron outputs are permutation-EQUIVARIANT and the masked mean/max pooled
  outputs are permutation-INVARIANT, matching the true symmetry of the hidden
  layer (permuting hidden neurons does not change the function). Because the
  input is a set, the same model reads networks of any width.
  Heads: clean-accuracy regression, backdoor logit, per-neuron backdoor score,
  and the backdoor's target class (trained on backdoored networks only).

FlatMLP (baseline)
  Concatenate all weights (zero-padded to width 96) into one vector -> MLP.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax


def _dense(key, n_in, n_out):
    return {"w": jax.random.normal(key, (n_in, n_out)) * math.sqrt(1.0 / n_in),
            "b": jnp.zeros(n_out)}


def _ln_params(d):
    return {"g": jnp.ones(d), "b": jnp.zeros(d)}


def _ln(p, x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * p["g"] + p["b"]


def _lin(p, x):
    return x @ p["w"] + p["b"]


# ----------------------------------------------------------------- NST
def init_nst(key, token_dim=75, d=96, n_layers=3, n_heads=4):
    ks = iter(jax.random.split(key, 8 + 6 * n_layers))
    layers = [{"ln1": _ln_params(d), "qkv": _dense(next(ks), d, 3 * d),
               "o": _dense(next(ks), d, d), "ln2": _ln_params(d),
               "ff1": _dense(next(ks), d, 2 * d), "ff2": _dense(next(ks), 2 * d, d)}
              for _ in range(n_layers)]
    return {"emb": _dense(next(ks), token_dim, d), "layers": layers,
            "ln_f": _ln_params(d),
            "nh1": _dense(next(ks), d, d), "nh2": _dense(next(ks), d, 1),
            "b2_emb": _dense(next(ks), 10, d),
            "g1": _dense(next(ks), 3 * d + 1, d), "g2": _dense(next(ks), d, 12)}, n_heads


def _attn(p, x, mask, n_heads):
    B, H, d = x.shape
    dh = d // n_heads
    q, k, v = jnp.split(_lin(p["qkv"], x), 3, axis=-1)
    q, k, v = (t.reshape(B, H, n_heads, dh).transpose(0, 2, 1, 3) for t in (q, k, v))
    s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh)            # (B, nh, H, H)
    s = jnp.where(mask[:, None, None, :], s, -1e9)               # mask padded keys
    o = jax.nn.softmax(s, axis=-1) @ v
    return _lin(p["o"], o.transpose(0, 2, 1, 3).reshape(B, H, d))


def nst_forward(params, n_heads, tok, mask, b2):
    """tok (B,H,75) standardized, mask (B,H) bool, b2 (B,10) standardized.
    Returns (acc_pred, bd_logit, neuron_score (B,H), target_logits (B,10))."""
    x = _lin(params["emb"], tok)
    for lp in params["layers"]:
        x = x + _attn(lp, _ln(lp["ln1"], x), mask, n_heads)
        x = x + _lin(lp["ff2"], jax.nn.gelu(_lin(lp["ff1"], _ln(lp["ln2"], x))))
    x = _ln(params["ln_f"], x)
    neuron = _lin(params["nh2"], jax.nn.gelu(_lin(params["nh1"], x)))[..., 0]
    m = mask[..., None].astype(x.dtype)
    n = m.sum(1)
    mean = (x * m).sum(1) / n
    mx = jnp.where(mask[..., None], x, -1e9).max(1)
    g = jnp.concatenate([mean, mx, _lin(params["b2_emb"], b2),
                         jnp.log(n) / jnp.log(96.0)], axis=-1)
    out = _lin(params["g2"], jax.nn.gelu(_lin(params["g1"], g)))
    return out[:, 0], out[:, 1], neuron, out[:, 2:]


# ----------------------------------------------------------------- Flat MLP
def init_flat(key, n_in, hidden=256):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"l1": _dense(k1, n_in, hidden), "l2": _dense(k2, hidden, hidden),
            "l3": _dense(k3, hidden, 2)}


def flat_forward(params, x):
    h = jax.nn.gelu(_lin(params["l1"], x))
    h = jax.nn.gelu(_lin(params["l2"], h))
    out = _lin(params["l3"], h)
    return out[:, 0], out[:, 1]


# ----------------------------------------------------------------- training
def _losses(acc_p, bd_l, acc_t, bd_t):
    l_acc = jnp.mean((acc_p - acc_t) ** 2)
    l_bd = jnp.mean(optax.sigmoid_binary_cross_entropy(bd_l, bd_t))
    return l_acc, l_bd


def train(model, params, data, idx_tr, idx_va, *, n_heads=None, epochs=60,
          batch=64, lr=1e-3, wd=1e-4, lam=1.0, seed=0, verbose=True,
          rescale_aug=None):
    """Generic trainer. `data` holds standardized numpy arrays:
       nst : tok, mask, b2, acc, bd, dz (per-model standardized delta)
       flat: x, acc, bd
    rescale_aug = (ratio, tok_mu, tok_sd): NST only, needs data["tok_raw"].
       Applies the ReLU positive-rescaling symmetry to every training network:
       neuron k gets (W1[:,k], b1[k]) * c_k and W2[k,:] / c_k with
       log c_k ~ U(-log ratio, log ratio). This leaves the network's function,
       and therefore every label (accuracy, backdoor, per-neuron delta), unchanged.
    Model selection (per task, on validation only): returns a dict with the
    parameters from the epoch with the lowest validation loss for each of
    acc / bd / neuron / target, plus "total" for the summed loss."""
    steps_per_epoch = math.ceil(len(idx_tr) / batch)
    sched = optax.cosine_decay_schedule(lr, epochs * steps_per_epoch)
    opt = optax.adamw(sched, weight_decay=wd)
    state = opt.init(params)

    def loss_fn(p, b):
        if model == "nst":
            acc_p, bd_l, neu, tgt = nst_forward(p, n_heads, b["tok"], b["mask"], b["b2"])
            la, lb = _losses(acc_p, bd_l, b["acc"], b["bd"])
            isbd = b["bd"] > 0.5
            w = b["mask"] & isbd[:, None]
            ln = jnp.sum(jnp.where(w, (neu - b["dz"]) ** 2, 0.0)) / jnp.maximum(w.sum(), 1)
            ce = optax.softmax_cross_entropy_with_integer_labels(tgt, b["target"])
            lt = jnp.sum(jnp.where(isbd, ce, 0.0)) / jnp.maximum(isbd.sum(), 1)
            return la + lb + lam * ln + lt, (la, lb, ln, lt)
        acc_p, bd_l = flat_forward(p, b["x"])
        la, lb = _losses(acc_p, bd_l, b["acc"], b["bd"])
        return la + lb, (la, lb, 0.0, 0.0)

    def augment(b, key):
        ratio, mu, sd = rescale_aug
        lc = jax.random.uniform(key, b["tok_raw"].shape[:2], minval=-jnp.log(ratio),
                                maxval=jnp.log(ratio))
        c = jnp.exp(lc)[..., None]
        sc = jnp.concatenate([jnp.repeat(c, 65, -1), jnp.repeat(1.0 / c, 10, -1)], -1)
        tok = (b["tok_raw"] * sc - mu) / sd
        return {**b, "tok": jnp.where(b["mask"][..., None], tok, 0.0)}

    @jax.jit
    def step(p, s, b, key):
        if rescale_aug is not None:
            b = augment(b, key)
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, l

    @jax.jit
    def eval_loss(p, b):
        return loss_fn(p, b)

    def take(idx):
        return {k: jnp.asarray(v[idx]) for k, v in data.items()}

    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 12345)
    va = take(idx_va)
    names = ("total", "acc", "bd", "neuron", "target")
    best = {k: np.inf for k in names}
    best_p = {k: params for k in names}
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(idx_tr)
        for i in range(0, len(perm), batch):
            key, sub = jax.random.split(key)
            params, state, _ = step(params, state, take(perm[i:i + batch]), sub)
        vl, comps = eval_loss(params, va)
        vals = [float(vl)] + [float(c) for c in comps]
        hist.append(vals)
        vl = vals[0]
        for k, v in zip(names, vals):
            if v < best[k]:
                best[k], best_p[k] = v, params
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  val_loss {vl:.4f}  (acc {float(comps[0]):.3f} "
                  f"bd {float(comps[1]):.3f} neuron {float(comps[2]):.3f})", flush=True)
    return best_p, hist
