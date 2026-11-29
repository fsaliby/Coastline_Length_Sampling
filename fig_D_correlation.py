"""Figure: how the correlation between resolutions widens the distribution of D.

For each method, two stage-2 fits (<prefix>_mc_fit.npz from coastline_mc_fit.py) of
the same stage-1 archive, in the same n_p window and with the same estimator:

    --curves samples      each curve takes every resolution from an independent draw
                          ("one independent campaign per resolution");
    --curves realisation  each curve is one stored realisation, whose resolutions are
                          correlated ("one campaign").

Both use exactly the same stored lengths; only their pairing across resolutions
differs, so the difference between the two distributions of D is the effect of the
correlation. One panel per method, on a common D axis: grey outline = samples,
coloured fill = realisation, with median (circle), 16-84 % (thick bar) and
2.5-97.5 % (thin bar) above. The medians, the 16-84 % half-widths and their ratio
are printed.

Preparing the fits (the stage-1 archives as in the README; random points need
--rp-sweep nested --save-samples, the yardstick --ys-seeds common)::

    for m in RP YS; do for c in samples realisation; do
      python coastline_mc_fit.py --input results/BZ_$m/BZ_${m}_pdfs.npz --curves $c \\
          --np-min 10 --np-max 100 --fit nonlinear --output-dir results/mc_fit \\
          --prefix BZ_${m}_$c
    done; done

Usage::

    python fig_D_correlation.py \\
        --rp results/mc_fit/BZ_RP_samples_mc_fit.npz results/mc_fit/BZ_RP_realisation_mc_fit.npz \\
        --ys results/mc_fit/BZ_YS_samples_mc_fit.npz results/mc_fit/BZ_YS_realisation_mc_fit.npz

Either --rp or --ys may be left out, for a single panel.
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

INDEPENDENT_COLOUR = "0.3"


# ----------------------------------------------------------------------- data
def load_D(path: Path, combination: str | None) -> dict:
    with np.load(path, allow_pickle=False) as z:
        tag = pick_combination(z, combination)
        D = np.asarray(z[f"{tag}_Df_samples"], float)
        return {
            "method": str(z["method"]),
            "curves": str(z["curves"]),
            "tag": tag,
            "resolution": np.asarray(z["resolution_used"], float),
            "length_mean": np.asarray(z["length_mean_used"], float),
            "D": D[np.isfinite(D)],
            "n_no_D": int(np.count_nonzero(~np.isfinite(D))),
        }


def load_pair(paths, method: str, combination: str | None, parser) -> tuple[dict, dict]:
    """(samples fit, realisation fit) of one method, checked to share their source."""
    ind, cor = (load_D(Path(p), combination) for p in paths)
    flag = f"--{method}"
    if ind["curves"] != "samples" or cor["curves"] != "realisation":
        parser.error(f"{flag}: give the --curves samples fit first and the --curves "
                     f"realisation fit second (got {ind['curves']}, {cor['curves']})")
    if ind["method"] != method or cor["method"] != method:
        parser.error(f"{flag}: the archives are not {METHOD_NAME[method]} fits")
    if ind["tag"] != cor["tag"]:
        parser.error(f"{flag}: different fits ({ind['tag']}, {cor['tag']}); use --combination")
    same_source = (np.array_equal(ind["resolution"], cor["resolution"])
                   and np.array_equal(ind["length_mean"], cor["length_mean"]))
    if not same_source:
        parser.error(f"{flag}: the two fits do not come from the same stage-1 archive and "
                     "n_p window")
    for d in (ind, cor):
        if d["n_no_D"]:
            print(f"note: {METHOD_NAME[method]}, {d['curves']}: {d['n_no_D']} curves with "
                  "beta >= 1 (no D) left out")
    return ind, cor


# --------------------------------------------------------------------- figure
def intervals(D: np.ndarray):
    return np.percentile(D, [2.5, 16.0, 50.0, 84.0, 97.5])


def plot(pairs: dict, out: Path, bins: int, dpi: int, legend: bool) -> None:
    # Range: union of the 0.1-99.9 % ranges of every distribution (not of the pooled
    # samples, which a fit with many more curves would dominate).
    ranges = np.array([np.percentile(d["D"], [0.1, 99.9]) for pair in pairs.values() for d in pair])
    lo, hi = ranges[:, 0].min(), ranges[:, 1].max()
    edges = np.linspace(lo, hi, bins + 1)

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 3.8),
                             sharex=True, constrained_layout=True, squeeze=False)
    for ax, (method, (ind, cor)) in zip(axes[0], pairs.items()):
        c = METHOD_COLOUR[method]
        h_cor, _ = np.histogram(cor["D"], bins=edges, density=True)
        h_ind, _ = np.histogram(ind["D"], bins=edges, density=True)
        ax.stairs(h_cor, edges, color=c, fill=True, alpha=0.25)
        ax.stairs(h_cor, edges, color=c, lw=1.2, label="realisation (correlated)")
        ax.stairs(h_ind, edges, color=INDEPENDENT_COLOUR, lw=1.2,
                  label="samples (independent)")
        peak = max(h_cor.max(), h_ind.max())

        widths = {}
        for k, (d, colour) in enumerate(((ind, INDEPENDENT_COLOUR), (cor, c))):
            p2, p16, p50, p84, p97 = intervals(d["D"])
            y = peak * (1.10 + 0.08 * k)
            ax.plot([p2, p97], [y, y], color=colour, lw=1.0)
            ax.plot([p16, p84], [y, y], color=colour, lw=4.0, solid_capstyle="butt")
            ax.plot(p50, y, "o", color="white", mec=colour, mew=1.5, ms=6)
            widths[d["curves"]] = 0.5 * (p84 - p16)
            print(f"{METHOD_NAME[method]:14s} {d['curves']:11s} D = {p50:.4f}, "
                  f"16-84 % half-width {widths[d['curves']]:.4f} ({d['D'].size} curves)")
        print(f"{METHOD_NAME[method]:14s} width ratio realisation / samples = "
              f"{widths['realisation'] / widths['samples']:.2f}")

        ax.set_ylim(0.0, peak * (1.50 if legend else 1.28))     # room for the legend
        ax.set_xlabel("fractal dimension $D$")
        if legend:
            ax.set_title(METHOD_NAME[method], fontsize=10)
            ax.legend(loc="upper right", fontsize=8, frameon=False)
    axes[0][0].set_ylabel("probability density")
    axes[0][0].set_xlim(lo, hi)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rp", nargs=2, metavar=("SAMPLES_FIT", "REALISATION_FIT"),
                   help="random-points fits with --curves samples and --curves realisation")
    p.add_argument("--ys", nargs=2, metavar=("SAMPLES_FIT", "REALISATION_FIT"),
                   help="yardstick fits with --curves samples and --curves realisation")
    p.add_argument("--combination",
                   help="fit to draw, e.g. nonlinear_none [default: the only one in the archives]")
    p.add_argument("--bins", type=int, default=80,
                   help="histogram bins, common to every panel, over the union of the "
                       "0.1-99.9 %% ranges of the distributions")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format [default: next to the first "
                        "realisation fit, <prefixes>_D_correlation.pdf]")
    p.add_argument("--legend", action="store_true", help="draw panel titles and legends")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)
    if args.rp is None and args.ys is None:
        p.error("give --rp, --ys or both")
    if args.bins < 5:
        p.error("--bins must be >= 5")

    pairs = {m: load_pair(getattr(args, m), m, args.combination, p)
             for m in ("rp", "ys") if getattr(args, m) is not None}
    out = args.output
    if out is None:
        real = [Path(getattr(args, m)[1]) for m in pairs]
        stems = [r.name.removesuffix(".npz").removesuffix("_mc_fit").removesuffix("_realisation")
                 for r in real]
        out = real[0].parent / f"{'_'.join(stems)}_D_correlation.pdf"
    plot(pairs, out, args.bins, args.dpi, args.legend)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
