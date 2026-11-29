"""Figure: distribution of the fitted dimension D, random points and yardstick.

Reads the stage-2 archives (<prefix>_mc_fit.npz written by coastline_mc_fit.py).
For each method: the density of D over the accepted Monte-Carlo curves (one
histogram per method, on common bins), and above it the median (dot), the
16-84 % interval (thick bar) and the 2.5-97.5 % interval (thin bar). The top axis
gives the exponent beta = 1 - 1/D. Curves with beta >= 1 have no D and are left
out (their number is printed).

Usage::

    python fig_D_distribution.py --rp-fit results/mc_fit/BZ_RP_realisation_mc_fit.npz \\
        --ys-fit results/mc_fit/BZ_YS_realisation_mc_fit.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fig_fit_compare import pick_combination  # noqa: E402
from fig_length_scale import METHOD_COLOUR, METHOD_NAME  # noqa: E402


# ----------------------------------------------------------------------- data
def load_params(path: Path, combination: str | None) -> dict:
    """Fitted-parameter samples of one stage-2 archive."""
    with np.load(path, allow_pickle=False) as z:
        tag = pick_combination(z, combination)
        return {
            "method": str(z["method"]),
            "tag": tag,
            "beta": np.asarray(z[f"{tag}_beta_samples"], float),
            "D": np.asarray(z[f"{tag}_Df_samples"], float),
            "A": np.asarray(z[f"{tag}_A_samples"], float),
            "pivot_np": float(z[f"{tag}_pivot_np"]),
        }


def load_pair(rp_path: Path, ys_path: Path, combination: str | None, parser) -> tuple:
    rp, ys = load_params(rp_path, combination), load_params(ys_path, combination)
    if rp["method"] != "rp" or ys["method"] != "ys":
        parser.error("--rp-fit needs a random-points fit and --ys-fit a yardstick fit")
    if rp["tag"] != ys["tag"]:
        parser.error(f"the archives hold different fits ({rp['tag']}, {ys['tag']}); "
                     "use --combination")
    return rp, ys


# --------------------------------------------------------------------- figure
def plot(rp: dict, ys: dict, out: Path, bins: int, dpi: int, legend: bool) -> None:
    finite = {m: d["D"][np.isfinite(d["D"])] for m, d in (("rp", rp), ("ys", ys))}
    for m, d in (("rp", rp), ("ys", ys)):
        n_out = d["D"].size - finite[m].size
        if n_out:
            print(f"note: {METHOD_NAME[m]}: {n_out} curves with beta >= 1 (no D) left out")
    both = np.concatenate(list(finite.values()))
    lo, hi = np.percentile(both, [0.1, 99.9])
    edges = np.linspace(lo, hi, bins + 1)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    peak = 0.0
    for m in ("rp", "ys"):
        c = METHOD_COLOUR[m]
        density, _ = np.histogram(finite[m], bins=edges, density=True)
        ax.stairs(density, edges, color=c, fill=True, alpha=0.25)
        ax.stairs(density, edges, color=c, lw=1.2, label=METHOD_NAME[m])
        peak = max(peak, density.max())

    # median and intervals, stacked above the histograms
    for k, m in enumerate(("rp", "ys")):
        c = METHOD_COLOUR[m]
        p2, p16, p50, p84, p97 = np.percentile(finite[m], [2.5, 16, 50, 84, 97.5])
        y = peak * (1.10 + 0.08 * k)
        ax.plot([p2, p97], [y, y], color=c, lw=1.0)
        ax.plot([p16, p84], [y, y], color=c, lw=4.0, solid_capstyle="butt")
        ax.plot(p50, y, "o", color="white", mec=c, mew=1.5, ms=6)
        print(f"{METHOD_NAME[m]:14s} D = {p50:.4f} [{p16:.4f}, {p84:.4f}] (16-84 %), "
              f"[{p2:.4f}, {p97:.4f}] (2.5-97.5 %)")

    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, peak * 1.28)
    ax.set_xlabel("fractal dimension $D$")
    ax.set_ylabel("probability density")
    top = ax.secondary_xaxis("top", functions=(lambda D: 1.0 - 1.0 / D,
                                               lambda b: 1.0 / (1.0 - b)))
    top.set_xlabel(r"exponent $\beta = 1 - 1/D$")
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
    p.add_argument("--bins", type=int, default=80,
                   help="histogram bins, common to both methods, over the 0.1-99.9 %% range")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format [default: next to the fit "
                        "archives, <rp prefix>_<ys prefix>_D.pdf]")
    p.add_argument("--legend", action="store_true", help="draw a legend")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)
    if args.bins < 5:
        p.error("--bins must be >= 5")

    rp, ys = load_pair(args.rp_fit, args.ys_fit, args.combination, p)
    out = args.output
    if out is None:
        stems = [a.name.removesuffix(".npz").removesuffix("_mc_fit") for a in (args.rp_fit, args.ys_fit)]
        out = args.rp_fit.parent / f"{stems[0]}_{stems[1]}_D.pdf"
    plot(rp, ys, out, args.bins, args.dpi, args.legend)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
