"""Figure: joint distribution of the amplitude A and the dimension D, both methods.

Reads the stage-2 archives (<prefix>_mc_fit.npz written by coastline_mc_fit.py).

Each archive reports A at its own pivot (with --pivot auto, a different n_p for each
method), so the amplitudes are first moved to a common pivot. This needs no new fit:
the model L = A ((n_p - 1) / x_c)**beta gives, for every Monte-Carlo curve,

    A' = A * ((n_p' - 1) / (n_p - 1))**beta,

the value of the same fitted curve at the new pivot n_p'.

For each method: the regions holding 68 % and 95 % of the curves (highest-density
regions of a 2-D histogram, lightly smoothed), and the median of A and D (dot).

Usage::

    python fig_A_D_joint.py --rp-fit results/mc_fit/BZ_RP_realisation_mc_fit.npz \\
        --ys-fit results/mc_fit/BZ_YS_realisation_mc_fit.npz --pivot 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from fig_D_distribution import load_pair  # noqa: E402
from fig_length_scale import METHOD_COLOUR, METHOD_NAME  # noqa: E402

LEVELS = (0.95, 0.68)          # probability enclosed by the drawn regions
FILL_ALPHA = {0.95: 0.15, 0.68: 0.40}


# ----------------------------------------------------------------------- data
def move_pivot(d: dict, pivot_np: float) -> np.ndarray:
    """A of every curve at the pivot n_p = pivot_np (same fitted curves)."""
    return d["A"] * ((pivot_np - 1.0) / (d["pivot_np"] - 1.0)) ** d["beta"]


def density_regions(x: np.ndarray, y: np.ndarray, bins: int, smooth: float):
    """2-D histogram over the 0.1-99.9 % range of x and y widened by 15 % on each side
    (so that the contours close inside it), smoothed by `smooth` bins.

    Returns the bin centres, the density and the density thresholds whose
    superlevel sets hold the fractions in LEVELS.
    """
    def padded(v):
        lo, hi = np.percentile(v, [0.1, 99.9])
        pad = 0.15 * (hi - lo)
        return lo - pad, hi + pad

    rx, ry = padded(x), padded(y)
    h, ex, ey = np.histogram2d(x, y, bins=bins, range=(rx, ry))
    if smooth > 0.0:
        h = gaussian_filter(h, smooth)
    flat = np.sort(h.ravel())[::-1]
    mass = np.cumsum(flat) / flat.sum()
    thresholds = [flat[np.searchsorted(mass, f)] for f in LEVELS]
    cx, cy = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    return cx, cy, h.T, thresholds          # h.T: rows follow y, as contour expects


# --------------------------------------------------------------------- figure
def plot(rp: dict, ys: dict, pivot_np: float, out: Path, bins: int | None, smooth: float,
         dpi: int, legend: bool) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    view = []                                  # 0.1-99.9 % ranges, for the axis limits
    for d in (rp, ys):
        m, c = d["method"], METHOD_COLOUR[d["method"]]
        A = move_pivot(d, pivot_np)
        keep = np.isfinite(d["D"]) & np.isfinite(A)
        A, D = A[keep], d["D"][keep]
        view.append((*np.percentile(A, [0.1, 99.9]), *np.percentile(D, [0.1, 99.9])))
        n_bins = bins if bins is not None else int(np.clip(2.0 * A.size ** (1 / 3), 20, 80))
        cx, cy, h, (t95, t68) = density_regions(A, D, n_bins, smooth)
        ax.contourf(cx, cy, h, levels=[t95, t68], colors=[c], alpha=FILL_ALPHA[0.95])
        ax.contourf(cx, cy, h, levels=[t68, h.max() * 1.001], colors=[c],
                    alpha=FILL_ALPHA[0.68])
        ax.contour(cx, cy, h, levels=[t95, t68], colors=[c], linewidths=(0.8, 1.2))
        a50, d50 = np.median(A), np.median(D)
        ax.plot(a50, d50, "o", color="white", mec=c, mew=1.5, ms=6,
                label=f"{METHOD_NAME[m]}")
        r = np.corrcoef(A, D)[0, 1]
        print(f"{METHOD_NAME[m]:14s} A({pivot_np:.4g}) = {a50:.4f} km, D = {d50:.4f}, "
              f"corr(A, D) = {r:+.3f}")

    v = np.array(view)
    (x0, x1), (y0, y1) = (v[:, 0].min(), v[:, 1].max()), (v[:, 2].min(), v[:, 3].max())
    ax.set_xlim(x0 - 0.05 * (x1 - x0), x1 + 0.05 * (x1 - x0))
    ax.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.05 * (y1 - y0))
    ax.set_xlabel(fr"amplitude $A$ at $n_p$ = {pivot_np:.3g} (km)")
    ax.set_ylabel("fractal dimension $D$")
    if legend:
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rp-fit", required=True, type=Path, help="random-points <prefix>_mc_fit.npz")
    p.add_argument("--ys-fit", required=True, type=Path, help="yardstick <prefix>_mc_fit.npz")
    p.add_argument("--combination",
                   help="fit to draw, e.g. nonlinear_none [default: the only one in the archives]")
    p.add_argument("--pivot", type=float,
                   help="common n_p at which A is shown (> 1) [default: geometric mean of the "
                        "two archives' pivots, printed]")
    p.add_argument("--bins", type=int,
                   help="bins per axis of each 2-D histogram [default: 2 N^(1/3) for N "
                        "curves, between 20 and 80]")
    p.add_argument("--smooth", type=float, default=1.0,
                   help="Gaussian smoothing of the 2-D histograms, in bins (0 = none)")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format [default: next to the fit "
                        "archives, <rp prefix>_<ys prefix>_A_D.pdf]")
    p.add_argument("--legend", action="store_true", help="draw a legend")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)
    if args.pivot is not None and not args.pivot > 1.0:
        p.error("--pivot must be > 1")
    if (args.bins is not None and args.bins < 10) or args.smooth < 0.0:
        p.error("need --bins >= 10 and --smooth >= 0")

    rp, ys = load_pair(args.rp_fit, args.ys_fit, args.combination, p)
    pivot = args.pivot
    if pivot is None:
        pivot = float(np.sqrt(rp["pivot_np"] * ys["pivot_np"]))
        print(f"common pivot n_p = {pivot:.4g} (archives: RP {rp['pivot_np']:.4g}, "
              f"YS {ys['pivot_np']:.4g}); fix it with --pivot")
    out = args.output
    if out is None:
        stems = [a.name.removesuffix(".npz").removesuffix("_mc_fit") for a in (args.rp_fit, args.ys_fit)]
        out = args.rp_fit.parent / f"{stems[0]}_{stems[1]}_A_D.pdf"
    plot(rp, ys, pivot, out, args.bins, args.smooth, args.dpi, args.legend)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
