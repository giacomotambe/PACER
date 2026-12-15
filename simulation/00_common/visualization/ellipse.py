"""Disegno dell'ellisse di covarianza {y : (y-mu)^T Sigma^-1 (y-mu) <= r^2}."""
import numpy as np
import matplotlib.patches as patches


def covariance_ellipse_patch(mu, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu, width=width, height=height, angle=angle, **kwargs)
