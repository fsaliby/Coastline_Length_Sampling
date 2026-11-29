"""Figure: measured length versus resolution, for one coastline_run.py archive.

Bottom axis: number of stations n_p.
    RP  the n_p of each resolution (fixed by construction).
    YS  the mean n_p over the realisations of each ruler. For the yardstick, n_p is
        not set but measured, and its relation to the ruler d is not one-to-one; the
        mean is used because it decreases strictly with d (which the top axis needs)
        and because it is the n_p with which coastline_mc_fit.py selects resolutions
        (--np-min / --np-max). The spread of n_p at each ruler is drawn as a
        horizontal bar.
Top axis: length scale of each resolution, read from the same archive.
    RP  mean chord <L> / (n_p - 1);
    YS  ruler d.
    It is interpolated between resolutions (log-log), so its ticks need not fall on
    a resolution.

Usage::

    python fig_length_scale.py --input results/BZ_YS/BZ_YS_pdfs.npz
    python fig_length_scale.py --input results/BZ_RP/BZ_RP_pdfs.npz --np-window 10 100

The archive is read directly; nothing is recomputed except percentiles of the
stored YS station counts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402

METHOD_COLOUR = {"rp": "tab:blue", "ys": "tab:orange"}
METHOD_NAME = {"rp": "random points", "ys": "yardstick"}
SCALE_LABEL = {
    "rp": r"mean chord $\langle L\rangle/(n_p-1)$ (km)",
    "ys": r"ruler $d$ (km)",
}
NP_SPREAD = (2.5, 97.5)        # percentiles of the YS station counts drawn as bars


# ----------------------------------------------------------------------- data
def load(path: Path) -> dict:
    """Everything the figure needs, from a coastline_run.py archive."""
    with np.load(path, allow_pickle=False) as z:
        method = str(z["method"])
        d = {
            "method": method,
            "scale": np.asarray(z["effective_ruler_km"], float),
            "mean": np.asarray(z["mean"], float),
            "median": np.asarray(z["median"], float),
            "q1": np.asarray(z["q1"], float),
            "q3": np.asarray(z["q3"], float),
            "p2_5": np.asarray(z["p2_5"], float),
            "p97_5": np.asarray(z["p97_5"], float),
            "richardson_dimension": np.asarray(z["richardson_dimension"], float),
            "curve_length": float(z["reference_length_km"]),
            "polyline_length": float(z["polyline_length_km"]),
        }
        if method == "rp":
            d["n_p"] = np.asarray(z["resolution"], float)
        else:
            d["n_p"] = np.asarray(z["n_points_mean"], float)
            counts = np.asarray(z["n_points_samples"])
            d["n_p_lo"], d["n_p_hi"] = np.percentile(counts, NP_SPREAD, axis=1)
    order = np.argsort(d["n_p"])
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            d[k] = v[order]
    if not np.all(np.diff(d["n_p"]) > 0.0):
        raise ValueError("n_p must increase strictly across resolutions")
    if not np.all(np.diff(d["scale"]) < 0.0):
        raise ValueError("the length scale must decrease strictly as n_p increases")
    return d


def loglog_map(x: np.ndarray, y: np.ndarray):
    """y(x) by linear interpolation in log-log, extrapolated linearly past the ends.

    x must be increasing. Used for the top axis, which needs a function defined
    beyond the data (tick positions) and its inverse.
    """
    lx, ly = np.log(x), np.log(y)

    def f(v):
        with np.errstate(divide="ignore", invalid="ignore"):
            lv = np.log(np.asarray(v, dtype=float))
        out = np.interp(lv, lx, ly)
        left = (ly[1] - ly[0]) / (lx[1] - lx[0])
        right = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
        out = np.where(lv < lx[0], ly[0] + (lv - lx[0]) * left, out)
        out = np.where(lv > lx[-1], ly[-1] + (lv - lx[-1]) * right, out)
        return np.exp(out)

    return f


# --------------------------------------------------------------------- figure
def plain_log_axis(axis, subs) -> None:
    """Log axis labelled with plain numbers (20, 30, 50 rather than 2 x 10^1)."""
    axis.set_major_locator(ticker.LogLocator(base=10.0, subs=subs))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(ticker.NullFormatter())


def plot(d: dict, out: Path, np_window: tuple[float, float] | None, dpi: int) -> None:
    method = d["method"]
    colour = METHOD_COLOUR[method]
    n_p = d["n_p"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    ax.set_xscale("log")
    ax.set_yscale("log")

    if np_window is not None:
        ax.axvspan(*np_window, color="0.92", zorder=0, label="fit window")

    ax.fill_between(n_p, d["p2_5"], d["p97_5"], color=colour, alpha=0.18, lw=0,
                    label="2.5–97.5 %")
    ax.fill_between(n_p, d["q1"], d["q3"], color=colour, alpha=0.35, lw=0,
                    label="25–75 %")
    marker = "o" if n_p.size <= 200 else None      # show where the resolutions are
    ax.plot(n_p, d["mean"], color=colour, lw=1.4, marker=marker, ms=2.5, label="mean")
    ax.plot(n_p, d["median"], color="k", lw=0.8, ls="--", label="median")
    if method == "ys":
        ax.hlines(d["mean"], d["n_p_lo"], d["n_p_hi"], color=colour, lw=0.8,
                  label=fr"$n_p$ {NP_SPREAD[0]:g}–{NP_SPREAD[1]:g} % per ruler")

    ax.axhline(d["curve_length"], color="0.3", lw=0.8, ls=":")
    ax.axhline(d["polyline_length"], color="0.3", lw=0.8, ls="-.")
    ax.annotate(f"curve {d['curve_length']:.2f} km", (0.02, d["curve_length"]),
                xycoords=("axes fraction", "data"), va="bottom", fontsize=8, color="0.3")
    ax.annotate(f"polyline {d['polyline_length']:.2f} km", (0.02, d["polyline_length"]),
                xycoords=("axes fraction", "data"), va="top", fontsize=8, color="0.3")

    lo = d["n_p_lo"].min() if method == "ys" else n_p.min()
    hi = d["n_p_hi"].max() if method == "ys" else n_p.max()
    ax.set_xlim(lo / 1.05, hi * 1.05)
    ax.set_ylim(d["p2_5"].min() / 1.05, max(d["curve_length"], d["p97_5"].max()) * 1.07)

    ax.set_xlabel(r"number of stations $n_p$" + (" (mean per ruler)" if method == "ys" else ""))
    ax.set_ylabel("measured length $L$ (km)")
    plain_log_axis(ax.xaxis, subs=(1.0, 2.0, 5.0))
    plain_log_axis(ax.yaxis, subs=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0))

    to_scale = loglog_map(n_p, d["scale"])
    to_np = loglog_map(d["scale"][::-1], n_p[::-1])
    top = ax.secondary_xaxis("top", functions=(to_scale, to_np))
    top.set_xlabel(SCALE_LABEL[method])
    plain_log_axis(top.xaxis, subs=(1.0, 2.0, 5.0))

    ax.legend(loc="lower right", fontsize=8, frameon=False,
              title=METHOD_NAME[method], title_fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, type=Path,
                   help="<prefix>_pdfs.npz written by coastline_run.py")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format "
                        "[default: <input dir>/<prefix>_length_scale.pdf]")
    p.add_argument("--np-window", type=float, nargs=2, metavar=("NP_MIN", "NP_MAX"),
                   help="shade this n_p interval (for example the fit window)")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)

    out = args.output
    if out is None:
        stem = args.input.name.removesuffix(".npz").removesuffix("_pdfs")
        out = args.input.parent / f"{stem}_length_scale.pdf"
    plot(load(args.input), out, args.np_window, args.dpi)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
