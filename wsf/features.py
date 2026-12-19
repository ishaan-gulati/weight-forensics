"""Hand-crafted baseline features. All are computed from weights only, except
metadata_features, which uses the training hyperparameters (a sanity check:
the backdoor label is sampled independently of them)."""
import numpy as np

QS = (0.0, 0.25, 0.5, 0.75, 1.0)


def metadata_features(meta, idx):
    return np.array([[meta[i]["width"], meta[i]["steps"], np.log(meta[i]["lr"]),
                      np.log(meta[i]["wd"]), meta[i]["init_scale"], meta[i]["subsample"],
                      meta[i]["label_noise"]] for i in idx], np.float64)


def _stats(v):
    return [v.mean(), v.std(), *np.quantile(v, QS)]


def stat_features(Z, idx):
    """Unterthiner et al. (2020)-style layer statistics: mean, std and 5 quantiles
    of each parameter tensor (28 features). Uses only real (unpadded) neurons."""
    out = []
    for i in idx:
        h = Z["mask"][i].sum()
        f = []
        for v in (Z["W1"][i, :, :h], Z["b1"][i, :h], Z["W2"][i, :h], Z["b2"][i]):
            f += _stats(np.ravel(v))
        out.append(f)
    return np.array(out, np.float64)


def forensic_features(Z, idx):
    """Stronger hand-crafted 'forensic' features aimed at backdoors:
    layer stats + sorted per-input-pixel weight norms (raw and relative to the
    median, so location-free) + sorted per-class output norms and biases."""
    base = stat_features(Z, idx)
    out = []
    for i in idx:
        h = Z["mask"][i].sum()
        pix = np.linalg.norm(Z["W1"][i, :, :h], axis=1)          # (64,)
        pix_s = np.sort(pix)[::-1]
        cls = np.linalg.norm(Z["W2"][i, :h], axis=0)             # (10,)
        out.append(np.concatenate([pix_s, pix_s / (np.median(pix) + 1e-8),
                                   np.sort(cls)[::-1], np.sort(Z["b2"][i])[::-1],
                                   [np.log(h)]]))
    return np.concatenate([base, np.array(out)], axis=1)
