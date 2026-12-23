"""Shared 2D projection (PCA or t-SNE) scatter with density contours."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def fit_project(groups):
    """groups: {label: (N_g, d) array}."""
    labels = list(groups)
    pooled = np.concatenate([groups[k] for k in labels], axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(pooled)
    return _slice_back(proj, groups, labels), pca.explained_variance_ratio_


def fit_project_tsne(groups, perplexity=30, seed=0):
    """Same as fit_project, but with t-SNE instead of PCA."""
    from sklearn.manifold import TSNE
    labels = list(groups)
    pooled = np.concatenate([groups[k] for k in labels], axis=0)
    perp = max(2, min(perplexity, (len(pooled) - 1) // 3))
    proj = TSNE(n_components=2, perplexity=perp, init="pca", random_state=seed).fit_transform(pooled)
    return _slice_back(proj, groups, labels), None


def _slice_back(proj, groups, labels):
    out, i = {}, 0
    for k in labels:
        n = len(groups[k])
        out[k] = proj[i:i + n]
        i += n
    return out


def depth_layers(n_layers, fracs=(0.25, 0.5, 0.75)):
    """3 representative depths (early, middle, late) as actual layer indices."""
    return [round(f * (n_layers - 1)) for f in fracs]


def _kde_grid(xy, xlim, ylim, n=80):
    from scipy.stats import gaussian_kde
    if len(xy) < 3 or np.ptp(xy, axis=0).min() == 0:
        return None
    kde = gaussian_kde(xy.T)
    xs = np.linspace(*xlim, n)
    ys = np.linspace(*ylim, n)
    X, Y = np.meshgrid(xs, ys)
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    return X, Y, Z


def _hdr_level(Z, mass=0.5):
    """The one density level whose super-level set holds `mass` of the total probability."""
    z = np.sort(Z.ravel())[::-1]
    cum = np.cumsum(z)
    cum /= cum[-1]
    idx = min(int(np.searchsorted(cum, mass)), len(z) - 1)
    return float(z[idx])


def scatter_contour(ax, proj, colors, evr=None, labels=None, legend=True):
    """proj: {label: (N,2)}, colors: {label: mpl colour}."""
    labels = labels or {}
    all_xy = np.concatenate(list(proj.values()), axis=0)
    pad = 0.08 * (all_xy.max(0) - all_xy.min(0) + 1e-9)
    xlim = (all_xy[:, 0].min() - pad[0], all_xy[:, 0].max() + pad[0])
    ylim = (all_xy[:, 1].min() - pad[1], all_xy[:, 1].max() + pad[1])
    for k, xy in proj.items():
        ax.scatter(xy[:, 0], xy[:, 1], s=10, alpha=0.5, color=colors[k], label=labels.get(k, k), linewidths=0)
        grid = _kde_grid(xy, xlim, ylim)
        if grid is not None:
            X, Y, Z = grid
            ax.contour(X, Y, Z, levels=[_hdr_level(Z)], colors=[colors[k]], linewidths=1.2, alpha=0.9)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("PC1" if evr is not None else "t-SNE 1")
    ax.set_ylabel("PC2" if evr is not None else "t-SNE 2")
    if legend:
        ax.legend(fontsize=8, frameon=False, loc="best")
