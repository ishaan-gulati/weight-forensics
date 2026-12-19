"""Correctness checks. Run: python -m pytest tests -q"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.data import apply_trigger, load_splits  # noqa: E402
from wsf.nst import init_nst, nst_forward  # noqa: E402
from wsf.zoo import _eval_single, _loss, _margin, _train_single, forward  # noqa: E402

jax.config.update("jax_enable_x64", False)


def _rand_params(h=12, seed=0):
    r = np.random.default_rng(seed)
    return {"W1": r.standard_normal((64, h)).astype(np.float32) * 0.3,
            "b1": r.standard_normal(h).astype(np.float32) * 0.1,
            "W2": r.standard_normal((h, 10)).astype(np.float32) * 0.3,
            "b2": r.standard_normal(10).astype(np.float32) * 0.1}


def test_splits_disjoint_and_sizes():
    S = load_splits(0)
    assert [len(S[k][1]) for k in ("train", "defender", "test")] == [1000, 257, 540]
    rows = [set(map(bytes, S[k][0])) for k in S]
    # digits contains a few exact duplicate images; overlap must be tiny
    assert len(rows[0] & rows[2]) <= 3


def test_patch_trigger():
    X = np.zeros((2, 64), np.float32)
    out = apply_trigger(X, {"type": "patch", "target": 0, "size": 2, "row": 6, "col": 1})
    img = out.reshape(2, 8, 8)
    assert img[:, 6:8, 1:3].min() == 1.0 and img.sum() == 2 * 4
    assert X.sum() == 0  # input not modified in place


def test_blend_trigger():
    X = np.full((1, 64), 0.5, np.float32)
    pat = np.linspace(0, 1, 64).astype(np.float32)
    out = apply_trigger(X, {"type": "blend", "target": 0, "alpha": 0.2, "pattern": pat})
    np.testing.assert_allclose(out[0], 0.8 * 0.5 + 0.2 * pat, rtol=1e-6)


def test_adamw_matches_optax():
    """Hand-written vmapped AdamW must equal optax.adamw (decay on W only)."""
    r = np.random.default_rng(1)
    X = jnp.asarray(r.random((50, 64)), jnp.float32)
    y = jnp.asarray(r.integers(0, 10, 50), jnp.int32)
    m = jnp.asarray(r.random(50) < 0.8, jnp.float32)
    p0 = {k: jnp.asarray(v) for k, v in _rand_params().items()}
    lr, wd, steps = 3e-3, 1e-2, 7
    ours = _train_single(p0, X, y, m, lr, wd, steps)
    opt = optax.adamw(lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=wd,
                      mask={"W1": True, "b1": False, "W2": True, "b2": False})
    p, s = p0, opt.init(p0)
    for _ in range(steps):
        g = jax.grad(_loss)(p, X, y, m)
        u, s = opt.update(g, s, p)
        p = optax.apply_updates(p, u)
    for k in p:
        np.testing.assert_allclose(ours[k], p[k], rtol=1e-4, atol=1e-6)


def test_ablation_delta_matches_explicit_zeroing():
    """delta[k] computed by the rank-1 shortcut must equal actually zeroing neuron k."""
    r = np.random.default_rng(2)
    p = _rand_params(h=10, seed=3)
    X = r.random((40, 64)).astype(np.float32)
    y = r.integers(0, 10, 40).astype(np.int32)
    target = 4
    Xt = X.copy(); Xt[:, :4] = 1.0
    valid = y != target
    _, _, delta, _ = _eval_single(p, X, y, Xt, valid, target, X)
    z0, _ = forward(p, Xt)
    m0 = np.asarray(_margin(z0, target))
    for k in range(10):
        q = {kk: v.copy() for kk, v in p.items()}
        q["W2"][k] = 0.0
        zk, _ = forward(q, Xt)
        mk = np.asarray(_margin(zk, target))
        np.testing.assert_allclose(delta[k], (m0 - mk)[valid].mean(), rtol=1e-4, atol=1e-5)


def test_hidden_permutation_preserves_function():
    p = _rand_params(h=16)
    X = np.random.default_rng(4).random((20, 64)).astype(np.float32)
    perm = np.random.default_rng(5).permutation(16)
    q = {"W1": p["W1"][:, perm], "b1": p["b1"][perm], "W2": p["W2"][perm], "b2": p["b2"]}
    np.testing.assert_allclose(forward(p, X)[0], forward(q, X)[0], rtol=1e-5, atol=1e-5)


def test_nst_permutation_invariance_and_equivariance():
    params, nh = init_nst(jax.random.PRNGKey(0))
    r = np.random.default_rng(6)
    H, h = 96, 37
    tok = np.zeros((1, H, 75), np.float32); tok[0, :h] = r.standard_normal((h, 75))
    mask = np.zeros((1, H), bool); mask[0, :h] = True
    b2 = r.standard_normal((1, 10)).astype(np.float32)
    a1, d1, n1, t1 = nst_forward(params, nh, tok, mask, b2)
    # permute the real neurons AND scatter them among padded slots
    slots = r.permutation(H)[:h]
    tok2 = np.zeros_like(tok); tok2[0, slots] = tok[0, :h]
    mask2 = np.zeros_like(mask); mask2[0, slots] = True
    a2, d2, n2, t2 = nst_forward(params, nh, tok2, mask2, b2)
    np.testing.assert_allclose(a1, a2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(d1, d2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(t1, t2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(n1)[0, :h], np.asarray(n2)[0, slots],
                               rtol=1e-4, atol=1e-5)
    # padded content must be ignored entirely
    tok3 = tok.copy(); tok3[0, h:] = 123.0
    a3, d3, _, _ = nst_forward(params, nh, tok3, mask, b2)
    np.testing.assert_allclose(a1, a3, rtol=1e-5, atol=1e-6)


def test_relu_rescaling_preserves_function():
    """The augmentation's symmetry: (W1[:,k], b1[k]) * c, W2[k,:] / c, c > 0."""
    p = _rand_params(h=16)
    X = np.random.default_rng(7).random((20, 64)).astype(np.float32)
    c = np.exp(np.random.default_rng(8).uniform(-np.log(2), np.log(2), 16)).astype(np.float32)
    q = {"W1": p["W1"] * c, "b1": p["b1"] * c, "W2": p["W2"] / c[:, None], "b2": p["b2"]}
    np.testing.assert_allclose(forward(p, X)[0], forward(q, X)[0], rtol=1e-4, atol=1e-5)


def test_train_rescale_aug_matches_token_layout():
    """Token layout is [W1 col (64), b1 (1), W2 row (10)]: augmentation scales the
    first 65 entries by c and the last 10 by 1/c, i.e. exactly the symmetry above."""
    from wsf.load import tokens
    p = _rand_params(h=5)
    Z = {"W1": p["W1"][None], "b1": p["b1"][None], "W2": p["W2"][None]}
    tk = tokens(Z)[0]
    np.testing.assert_allclose(tk[:, :64], p["W1"].T)
    np.testing.assert_allclose(tk[:, 64], p["b1"])
    np.testing.assert_allclose(tk[:, 65:], p["W2"])
