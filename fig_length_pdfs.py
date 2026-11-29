"""Figure: length PDFs at selected station counts, random points and yardstick.

Reads stage-1 <prefix>_pdfs.npz archives written by coastline_run.py. The upper
panel shows P(L | n_p) for RP; the lower shows P(L | d) for YS, choosing the
ruler with mean station count closest to each requested n_p. The same colour
and line style identify each target in both panels. Labels give actual
resolutions; no interpolation, pooling or smoothing of PDFs is performed.

Symbolic station counts (min, mid, max) refer to the RP resolution grid.
The midpoint is geometric by default, or arithmetic with --mid-scale linear;
it is snapped to the nearest available RP resolution. Numeric and symbolic
counts may be mixed. YS always uses the ruler closest to the same target.

Stored histogram densities and edges are used directly, so even large archives
need not load the individual Monte-Carlo samples. Point masses are shown as
vertical lines rather than artificial finite-density peaks.

Usage::

    python fig_length_pdfs.py --rp results/BZ_RP/BZ_RP_pdfs.npz \\
        --ys results/BZ_YS/BZ_YS_pdfs.npz --np 10 20 30 50 --central mean

    # Automatically select low, intermediate and high resolutions:
    python fig_length_pdfs.py --rp RP_pdfs.npz --ys YS_pdfs.npz --np min mid max
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


# ----------------------------------------------------------------------- data
def load(path: Path, method: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if str(z["method"]) != method:
            raise ValueError(f"{path}: expected method {method}")
        d = {k: np.asarray(z[k], float) for k in (
            "resolution", "mean", "median", "std", "length_hist_density",
            "length_bin_edges", "hist_pointmass",
        )}
        d["pointmass"] = np.asarray(z["hist_is_pointmass"], bool)
        d["n_p"] = d["resolution"] if method == "rp" else np.asarray(z["n_points_mean"], float)
        d["reference"] = float(z["reference_length_km"])
    if d["n_p"].size == 0 or not np.all(np.isfinite(d["n_p"])):
        raise ValueError(f"{path}: no valid resolution grid")
    return d


def np_arg(value: str) -> int | str:
    """Parse an explicit station count or a symbolic resolution."""
    if value.lower() in ("min", "mid", "max"):
        return value.lower()
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer >= 2 or min, mid, max") from None
    if n < 2:
        raise argparse.ArgumentTypeError("station count must be >= 2")
    return n


def resolve_targets(tokens: list[int | str], rp: dict, mid_scale: str) -> list[int]:
    """Resolve symbolic targets on the RP grid, shared by both methods."""
    grid = np.asarray(rp["n_p"], float)
    if np.any(grid < 2) or np.any(grid != np.rint(grid)):
        raise ValueError("RP station counts must be integers >= 2")
    lo, hi = grid.min(), grid.max()
    middle = np.sqrt(lo * hi) if mid_scale == "log" else (lo + hi) / 2
    # Nearest in the chosen coordinate, with ties resolved towards smaller n_p.
    grid = np.sort(grid)
    distance = (np.abs(np.log(grid / middle)) if mid_scale == "log"
                else np.abs(grid - middle))
    symbolic = {"min": int(lo), "mid": int(grid[np.argmin(distance)]), "max": int(hi)}
    targets = []
    for token in tokens:
        n = symbolic[token] if isinstance(token, str) else token
        if isinstance(token, str):
            print(f"RP reference: {token} -> n_p = {n}")
        if n in targets:
            raise ValueError(f"multiple --np arguments resolve to n_p = {n}; choose distinct targets")
        targets.append(n)
    return sorted(targets)


def select(d: dict, targets: list[int], method: str, max_error: float | None) -> list[int]:
    indices = []
    for target in targets:
        i = int(np.argmin(np.abs(d["n_p"] - target)))
        actual = d["n_p"][i]
        error = abs(actual - target)
        if max_error is not None and error > max_error:
            raise ValueError(f"{method.upper()}: target {target}, nearest {actual:.6g}, "
                             f"difference {error:.6g} exceeds --max-np-error")
        if i in indices:
            raise ValueError(f"{method.upper()}: multiple targets select the same resolution "
                             f"(n_p = {actual:.6g}); choose more widely spaced targets")
        indices.append(i)
        ruler = f", d = {d['resolution'][i]:.6g} km" if method == "ys" else ""
        outside = " [outside available range]" if not d["n_p"].min() <= target <= d["n_p"].max() else ""
        print(f"{method.upper()} target {target:5d}: n_p = {actual:.6g}{ruler}{outside}; "
              f"mean = {d['mean'][i]:.6g}, median = {d['median'][i]:.6g}, "
              f"std = {d['std'][i]:.6g} km")
    return indices


# --------------------------------------------------------------------- figure
def plot(rp: dict, ys: dict, targets: list[int], args) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True,
                             sharey=args.sharey, constrained_layout=True)
    colours = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(targets)))
    styles = ("-", "--", "-.", ":")

    for ax, d, method in zip(axes, (rp, ys), ("rp", "ys")):
        indices = select(d, targets, method, args.max_np_error)
        for k, (target, i) in enumerate(zip(targets, indices)):
            c, ls = colours[k], styles[k % len(styles)]
            actual = d["n_p"][i]
            if method == "rp":
                label = fr"$n_p$ = {actual:g}"
            else:
                label = fr"$\langle n_p\rangle$ = {actual:.4g}, $d$ = {d['resolution'][i]:.4g} km"
            if method == "rp" and actual != target:
                label += f" (target {target})"
            if d["pointmass"][i]:
                ax.axvline(d["hist_pointmass"][i], color=c, ls=ls, lw=1.5,
                           label=label + r" ($\delta$)")
                continue
            edges = d["length_bin_edges"][i]
            density = d["length_hist_density"][i]
            if args.fill:
                ax.stairs(density, edges, color=c, fill=True, alpha=0.12, lw=0)
            ax.stairs(density, edges, color=c, ls=ls, lw=1.5, label=label)
            # Mark the central statistics at the bottom of the panel, avoiding
            # vertical lines across the PDFs. Positions are in data coordinates.
            for key, marker in (("mean", "o"), ("median", "v")):
                if args.central in (key, "both"):
                    ax.plot(d[key][i], 0.025 if key == "mean" else 0.065,
                            marker=marker, color=c, ms=4, transform=ax.get_xaxis_transform())
        if args.reference_line:
            ax.axvline(d["reference"], color="0.4", lw=0.9, ls=":", label="reference length")
        if args.log_y:
            ax.set_yscale("log", nonpositive="mask")
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(r"probability density (km$^{-1}$)")
        ax.set_title("Random points" if method == "rp" else "Yardstick", loc="left", fontsize=10)
        if not args.no_legend:
            from matplotlib.lines import Line2D
            handles, labels = ax.get_legend_handles_labels()
            for key, marker in (("mean", "o"), ("median", "v")):
                if args.central in (key, "both"):
                    handles.append(Line2D([], [], marker=marker, color="0.3", ls="none", ms=4))
                    labels.append(key)
            ax.legend(handles, labels, fontsize=8, frameon=False, loc="best")

    axes[-1].set_xlabel("measured length $L$ (km)")
    if args.xlim is not None:
        axes[-1].set_xlim(*args.xlim)
    else:
        axes[-1].margins(x=0.04)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"wrote {out}")


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rp", required=True, type=Path, help="random-points <prefix>_pdfs.npz")
    p.add_argument("--ys", required=True, type=Path, help="yardstick <prefix>_pdfs.npz")
    p.add_argument("--np", required=True, nargs="+", type=np_arg, metavar="NP",
                   help="target station counts or min, mid, max (RP grid); nearest resolution is used")
    p.add_argument("--mid-scale", choices=("log", "linear"), default="log",
                   help="symbolic mid: geometric (log, default) or arithmetic midpoint of the RP range")
    p.add_argument("--max-np-error", type=float, metavar="DELTA",
                   help="reject a match differing by more than DELTA stations")
    p.add_argument("--central", choices=("none", "mean", "median", "both"), default="none",
                   help="mark central statistics (mean: circle; median: triangle)")
    p.add_argument("--fill", action="store_true", help="lightly fill histogram outlines")
    p.add_argument("--sharey", action="store_true", help="share vertical axis as well")
    p.add_argument("--log-y", action="store_true", help="logarithmic density axis")
    p.add_argument("--xlim", nargs=2, type=float, metavar=("L_MIN", "L_MAX"),
                   help="display range in km; does not renormalise PDFs")
    p.add_argument("--reference-line", action="store_true", help="mark reference curve length")
    p.add_argument("--no-legend", action="store_true", help="hide legends")
    p.add_argument("--output", type=Path, help="output figure (default: next to RP archive)")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)
    if args.max_np_error is not None and (not np.isfinite(args.max_np_error) or args.max_np_error < 0):
        p.error("--max-np-error must be finite and non-negative")
    if args.xlim is not None and (not np.all(np.isfinite(args.xlim)) or args.xlim[0] >= args.xlim[1]):
        p.error("--xlim requires finite L_MIN < L_MAX")
    if args.dpi <= 0:
        p.error("--dpi must be positive")
    if args.output is None:
        stems = [a.name.removesuffix(".npz").removesuffix("_pdfs") for a in (args.rp, args.ys)]
        args.output = args.rp.parent / f"{'_'.join(stems)}_length_pdfs.pdf"
    try:
        rp, ys = load(args.rp, "rp"), load(args.ys, "ys")
        if not np.isclose(rp["reference"], ys["reference"], rtol=1e-9, atol=0):
            raise ValueError("the archives have different reference curve lengths")
        plot(rp, ys, resolve_targets(args.np, rp, args.mid_scale), args)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
