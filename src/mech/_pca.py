"""Shared 2D-projection-scatter-plus-density-contour plot: several labelled
groups of high-dimensional points, projected onto one shared 2D basis fit
jointly across all of them (PCA, or t-SNE for a possibly more separated
view -- t-SNE has no linear "explained variance" and no true fit/transform
split, but fitting it once on every group pooled together and slicing the
single joint embedding back out per group is the direct analogue of what
fit_project already does for PCA, and needs no new data). Used by
direction_norms.py (positive vs. negative probe activations) and bounds.py
(baseline/instructed/LAS/CLAS generated-token representations).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def fit_project(groups):
    """groups: {label: (N_g, d) array}. -> ({label: (N_g, 2) array}, explained_variance_ratio),
    fit on the pooled points."""
    labels = list(groups)
    pooled = np.concatenate([groups[k] for k in labels], axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(pooled)
    return _slice_back(proj, groups, labels), pca.explained_variance_ratio_


def fit_project_tsne(groups, perplexity=30, seed=0):
    """Same shape as fit_project, but t-SNE instead of PCA -> ({label: (N_g, 2)}, None)
    (t-SNE axes have no variance-explained interpretation, so evr is None)."""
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
    """3 representative depths (early, middle, late) as actual layer indices --
    shared by bounds.py and direction_norms.py so both plot the same 3 depths
    the same way."""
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
    """The one density level whose super-level set holds `mass` of the total
    probability -- a proper highest-density-region contour, not an
    arbitrary auto-picked level. `ax.contour(Z, levels=N)` instead spaces N
    levels evenly across Z's raw min-max range, which is scale-dependent: on
    a peaked KDE surface that lands on whatever value happens to fall in
    that range, giving a tiny ring near the peak for one class and a huge
    one near the tail for another -- not a consistent "boundary of the
    distribution" across panels or classes."""
    z = np.sort(Z.ravel())[::-1]
    cum = np.cumsum(z)
    cum /= cum[-1]
    idx = min(int(np.searchsorted(cum, mass)), len(z) - 1)
    return float(z[idx])


def scatter_contour(ax, proj, colors, evr=None, labels=None, legend=True):
    """proj: {label: (N,2)}, colors: {label: mpl colour}. Scatter + a single
    KDE contour ring per group (one boundary each, not several nested
    levels), on a shared 2D axis. No title -- these are meant to sit side by
    side in a paper figure, where the layout/caption (or the filename, for a
    plot split into one file per panel) says what each one is. Axes are
    labelled just "PC1"/"PC2" (evr not given is a t-SNE) -- the fitted
    axis's own units aren't meaningful enough here to caption with percent
    variance. `labels` optionally renames a key for the legend only (e.g.
    "LAS" -> "CAA") without touching `proj`/`colors`' own keys. `legend=False`
    for a panel that will sit next to another one that already carries it."""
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
