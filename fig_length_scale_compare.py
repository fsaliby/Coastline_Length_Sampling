"""Figure: measured length versus resolution, random points and yardstick together.

Upper panel: the evolution of both methods against the number of stations n_p.
Random points: mean with 25-75 % and 2.5-97.5 % bands. Yardstick: mean only, as a
line, at the mean n_p of each ruler (its spread, and that of n_p, are in the lower
panel and in fig_length_scale.py). The top axis is the yardstick ruler d, from the
YS archive; random points have no ruler.
Lower panel: means and 25-75 % bands relative to the random-points mean at the same
n_p, <L>_RP(n_p), so that differences of a few per cent between the methods are
readable (the 2.5-97.5 % bands, much wider at small n_p, are left to the upper panel).
The random-points values are interpolated (log-log) at the yardstick n_p; yardstick
rulers whose mean n_p falls outside the random-points range are left out of it.

The two archives must describe the same curve (same reference length), which also
catches archives made from differently read input files.

Optional third panel (--local-d [rp|ys|both], default both): the local Richardson exponent
D = 1 - d ln<L> / d ln(scale), with scale the mean chord <L>/(n_p - 1) for random
points and the ruler d for the yardstick, as points: the `richardson_dimension`
column of each archive (finite differences between neighbouring resolutions). The
yardstick points scatter because its mean length has a ruler-to-ruler sawtooth,
which the finite differences amplify; the scatter grows as the rulers get closer
(smaller step in ln d). With --d-window, lines add a least-squares slope over a
sliding window of +/- that many decades of scale, which filters the sawtooth; they
are left undefined where the window would run past the data. With --local-d rp the
panel shows random points only: the smooth curve whose plateau supports the choice of
the fit window.

By default the figure has no legend and no reference lines, since the explanations go
in the figure caption; --legend and --reference-lines add them.

Usage::

    python fig_length_scale_compare.py --rp results/BZ_RP/BZ_RP_pdfs.npz \\
        --ys results/BZ_YS/BZ_YS_pdfs.npz --np-window 10 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fig_length_scale import (  # noqa: E402
    METHOD_COLOUR, METHOD_NAME, load, loglog_map, plain_log_axis,
)

BANDS = (("p2_5", "p97_5", 0.15), ("q1", "q3", 0.30))    # (low, high, alpha)
REL_BANDS = BANDS[1:]      # lower panel: 25-75 % only, so the offset between means stays readable


def check_same_curve(rp: dict, ys: dict) -> None:
    a, b = rp["curve_length"], ys["curve_length"]
    if abs(a - b) > 1e-9 * max(a, b):
        raise ValueError(
            f"the archives describe different curves (reference length {a:.6f} km for "
            f"RP, {b:.6f} km for YS); check --input-file, --input-format and the model "
            "options of the two coastline_run.py runs"
        )


def windowed_local_d(scale: np.ndarray, mean: np.ndarray, half_width: float) -> np.ndarray:
    """1 - slope of ln<L> against ln(scale), fitted over +/- half_width decades of scale.

    NaN where the window would extend past the first or last resolution.
    """
    x, y = np.log(scale), np.log(mean)
    h = half_width * np.log(10.0)
    out = np.full(x.size, np.nan)
    for i in range(x.size):
        if x[i] - h < x.min() or x[i] + h > x.max():
            continue
        sel = np.abs(x - x[i]) <= h
        if sel.sum() >= 3:
            out[i] = 1.0 - np.polyfit(x[sel], y[sel], 1)[0]
    return out


def plot(rp: dict, ys: dict, out: Path, np_window, dpi: int,
         reference_lines: bool, legend: bool, local_d: str | None,
         d_window: float | None) -> None:
    n_panels = 3 if local_d is not None else 2
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(6.4, 6.2 if n_panels == 2 else 8.0), sharex=True,
        constrained_layout=True, gridspec_kw={"height_ratios": (2.2, 1.0, 1.2)[:n_panels]},
    )
    ax, ax_rel = axes[0], axes[1]
    for a in axes:
        a.set_xscale("log")
        if np_window is not None:
            a.axvspan(*np_window, color="0.92", zorder=0)
    ax.set_yscale("log")

    # ---- upper panel: evolution of both methods; bands for random points only -------
    c_rp, c_ys = METHOD_COLOUR["rp"], METHOD_COLOUR["ys"]
    for lo, hi, alpha in BANDS:
        ax.fill_between(rp["n_p"], rp[lo], rp[hi], color=c_rp, alpha=alpha, lw=0)
    ax.plot(rp["n_p"], rp["mean"], color=c_rp, lw=1.4, label=f"{METHOD_NAME['rp']}, mean")
    ax.fill_between([], [], [], color=c_rp, alpha=BANDS[1][2], lw=0,
                    label=f"{METHOD_NAME['rp']}, 25–75 %")
    ax.fill_between([], [], [], color=c_rp, alpha=BANDS[0][2], lw=0,
                    label=f"{METHOD_NAME['rp']}, 2.5–97.5 %")
    ax.plot(ys["n_p"], ys["mean"], color=c_ys, lw=1.4, label=f"{METHOD_NAME['ys']}, mean")

    y_hi = max(rp["p97_5"].max(), ys["mean"].max())
    if reference_lines:
        ax.axhline(rp["curve_length"], color="0.3", lw=0.8, ls=":")
        ax.axhline(rp["polyline_length"], color="0.3", lw=0.8, ls="-.")
        ax.annotate(f"curve {rp['curve_length']:.2f} km", (0.02, rp["curve_length"]),
                    xycoords=("axes fraction", "data"), va="bottom", fontsize=8, color="0.3")
        ax.annotate(f"polyline {rp['polyline_length']:.2f} km", (0.02, rp["polyline_length"]),
                    xycoords=("axes fraction", "data"), va="top", fontsize=8, color="0.3")
        y_hi = max(y_hi, rp["curve_length"]) * 1.02    # room for the labels

    lo = min(rp["n_p"].min(), ys["n_p"].min())
    hi = max(rp["n_p"].max(), ys["n_p"].max())
    ax.set_xlim(lo / 1.05, hi * 1.05)
    y_lo = min(rp["p2_5"].min(), ys["mean"].min())
    ax.set_ylim(y_lo / 1.05, y_hi * 1.05)
    ax.set_ylabel("measured length $L$ (km)")
    plain_log_axis(ax.yaxis, subs=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0))
    if legend:
        ax.legend(loc="lower right", fontsize=8, frameon=False)

    top = ax.secondary_xaxis(
        "top", functions=(loglog_map(ys["n_p"], ys["scale"]),
                          loglog_map(ys["scale"][::-1], ys["n_p"][::-1])),
    )
    top.set_xlabel(r"yardstick ruler $d$ (km)")
    plain_log_axis(top.xaxis, subs=(1.0, 2.0, 5.0))

    # ---- lower panel: relative to the random-points mean ------------------------
    rp_mean = rp["mean"]
    for lo_k, hi_k, alpha in REL_BANDS:
        ax_rel.fill_between(rp["n_p"], 100 * (rp[lo_k] / rp_mean - 1),
                            100 * (rp[hi_k] / rp_mean - 1),
                            color=METHOD_COLOUR["rp"], alpha=alpha, lw=0)
    ax_rel.axhline(0.0, color=METHOD_COLOUR["rp"], lw=1.4)

    inside = (ys["n_p"] >= rp["n_p"].min()) & (ys["n_p"] <= rp["n_p"].max())
    n_ys = ys["n_p"][inside]
    rp_at_ys = loglog_map(rp["n_p"], rp_mean)(n_ys)
    for lo_k, hi_k, alpha in REL_BANDS:
        ax_rel.fill_between(n_ys, 100 * (ys[lo_k][inside] / rp_at_ys - 1),
                            100 * (ys[hi_k][inside] / rp_at_ys - 1),
                            color=METHOD_COLOUR["ys"], alpha=alpha, lw=0)
    ax_rel.plot(n_ys, 100 * (ys["mean"][inside] / rp_at_ys - 1),
                color=METHOD_COLOUR["ys"], lw=1.4, marker="o", ms=2.5)

    ax_rel.set_ylabel(r"$L/\langle L\rangle_{\mathrm{RP}} - 1$ (%)")

    # ---- optional panel: local Richardson exponent ------------------------------
    if local_d is not None:
        ax_d = axes[2]
        shown = (rp, ys) if local_d == "both" else (rp,) if local_d == "rp" else (ys,)
        for d in shown:
            c = METHOD_COLOUR[d["method"]]
            ax_d.plot(d["n_p"], d["richardson_dimension"], "o", color=c, ms=2.5,
                      alpha=0.6 if d_window is None else 0.35, mec="none")
            if d_window is not None:
                ax_d.plot(d["n_p"], windowed_local_d(d["scale"], d["mean"], d_window),
                          color=c, lw=1.4)
        ax_d.set_ylabel("local $D$")

    axes[-1].set_xlabel(r"number of stations $n_p$ (yardstick: mean per ruler)")
    plain_log_axis(axes[-1].xaxis, subs=(1.0, 2.0, 5.0))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rp", required=True, type=Path, help="random-points <prefix>_pdfs.npz")
    p.add_argument("--ys", required=True, type=Path, help="yardstick <prefix>_pdfs.npz")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format [default: next to the "
                        "archive directories, <rp prefix>_<ys prefix>_length_scale.pdf]")
    p.add_argument("--np-window", type=float, nargs=2, metavar=("NP_MIN", "NP_MAX"),
                   help="shade this n_p interval (for example the fit window)")
    p.add_argument("--reference-lines", action="store_true",
                   help="draw the curve and polyline lengths as horizontal lines")
    p.add_argument("--legend", action="store_true", help="draw a legend in the upper panel")
    p.add_argument("--local-d", nargs="?", const="both", choices=("rp", "ys", "both"),
                   help="add a third panel with the local Richardson exponent of these "
                        "methods (no value: both)")
    p.add_argument("--d-window", type=float, metavar="DECADES",
                   help="with --local-d, also draw the local exponent fitted over a "
                        "sliding window of +/- DECADES of the length scale (e.g. 0.15)")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)

    rp, ys = load(args.rp), load(args.ys)
    if rp["method"] != "rp" or ys["method"] != "ys":
        raise ValueError("--rp needs a random-points archive and --ys a yardstick archive")
    check_same_curve(rp, ys)

    out = args.output
    if out is None:
        stems = [a.name.removesuffix(".npz").removesuffix("_pdfs") for a in (args.rp, args.ys)]
        out = args.rp.parent.parent / f"{stems[0]}_{stems[1]}_length_scale.pdf"
    if args.d_window is not None and args.local_d is None:
        p.error("--d-window needs --local-d")
    if args.d_window is not None and not args.d_window > 0.0:
        p.error("--d-window must be positive")
    plot(rp, ys, out, args.np_window, args.dpi, args.reference_lines, args.legend,
         args.local_d, args.d_window)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
