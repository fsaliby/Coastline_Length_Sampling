"""Figure: power-law fits of random points and yardstick, in the fit window.

Reads the stage-2 archives (<prefix>_mc_fit.npz written by coastline_mc_fit.py) and,
for the yardstick station counts, the stage-1 archive each fit was made from.

Upper panel, for each method:
    model   L(n_p) = A ((n_p - 1) / x_c)**beta evaluated for every accepted curve of
            the Monte Carlo; line: median over the curves, band: 16-84 %;
    data    mean length at each resolution kept in the fit. Yardstick only: +/- 1 std
            as a vertical bar, and a horizontal bar with the 2.5-97.5 % range of n_p
            at each ruler (placed at its mean n_p). For random points the 16-84 %
            model band is close to the +/- 1 std of the data (resolutions of one
            realisation are strongly correlated, so each fitted curve follows its
            realisation), and the data bars are left out.
Lower panel: everything relative to the random-points median model at the same n_p,
in per cent, so that both the offset between the methods and the departures of each
from its own power law can be read.
Top axis: the yardstick ruler d, as in fig_length_scale_compare.py.

The model is a power law in x = n_p - 1, so on an n_p axis it bends slightly at
small n_p.

The yardstick stage-1 archive is found from the path recorded in the fit archive
(relative to the current directory when it is relative); --ys-source overrides it.

Usage::

    python fig_fit_compare.py --rp-fit results/mc_fit/BZ_RP_realisation_mc_fit.npz \\
        --ys-fit results/mc_fit/BZ_YS_realisation_mc_fit.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fig_length_scale import (  # noqa: E402
    METHOD_COLOUR, METHOD_NAME, NP_SPREAD, loglog_map, plain_log_axis,
)

MODEL_BAND = (16.0, 84.0)
N_GRID = 150                    # points of the model curves


# ----------------------------------------------------------------------- data
def pick_combination(z, wanted: str | None) -> str:
    available = [str(c) for c in z["combinations"]]
    if wanted is None:
        if len(available) != 1:
            raise ValueError(f"the archive has several fits {available}; choose one with --combination")
        return available[0]
    if wanted not in available:
        raise ValueError(f"combination {wanted!r} not in the archive (available: {available})")
    return wanted


def load_fit(path: Path, combination: str | None, source: Path | None) -> dict:
    """Data and model samples of one stage-2 archive (and stage-1 n_p spread for YS)."""
    with np.load(path, allow_pickle=False) as z:
        tag = pick_combination(z, combination)
        method = str(z["method"])
        d = {
            "method": method,
            "tag": tag,
            "resolution": np.asarray(z["resolution_used"], float),
            "n_p": np.asarray(z["n_points_mean_used"], float),
            "mean": np.asarray(z["length_mean_used"], float),
            "std": np.asarray(z["length_std_used"], float),
            "beta": np.asarray(z[f"{tag}_beta_samples"], float),
            "A": np.asarray(z[f"{tag}_A_samples"], float),
            "pivot_np": float(z[f"{tag}_pivot_np"]),
        }
        meta = json.loads(str(z["metadata_json"]))
    if method == "ys":
        src = source if source is not None else Path(meta["source_npz"])
        if not src.is_file():
            where = "given with --ys-source" if source is not None else (
                f"recorded in {path}; give the right path with --ys-source")
            raise FileNotFoundError(f"stage-1 archive {src} not found ({where})")
        with np.load(src, allow_pickle=False) as s:
            rows = [np.flatnonzero(s["resolution"] == r) for r in d["resolution"]]
            if any(r.size != 1 for r in rows):
                raise ValueError(f"{src} does not contain the rulers of {path}")
            counts = np.asarray(s["n_points_samples"])[np.concatenate(rows)]
        d["n_p_lo"], d["n_p_hi"] = np.percentile(counts, NP_SPREAD, axis=1)
    order = np.argsort(d["n_p"])
    for k in ("resolution", "n_p", "mean", "std", "n_p_lo", "n_p_hi"):
        if k in d:
            d[k] = d[k][order]
    return d


def model_percentiles(d: dict, n_p: np.ndarray, q) -> np.ndarray:
    """Percentiles q, over the Monte-Carlo curves, of the model at each n_p: (len(q), n)."""
    ln_ratio = np.log((n_p - 1.0) / (d["pivot_np"] - 1.0))
    ln_a = np.log(d["A"])
    out = np.empty((len(q), n_p.size))
    for j, r in enumerate(ln_ratio):         # one grid point at a time: no (curves x grid) array
        out[:, j] = np.exp(np.percentile(ln_a + d["beta"] * r, q))
    return out


# --------------------------------------------------------------------- figure
def plot(rp: dict, ys: dict, out: Path, dpi: int, legend: bool) -> None:
    fig, (ax, ax_rel) = plt.subplots(
        2, 1, figsize=(6.4, 6.2), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": (2.2, 1.0)},
    )
    for a in (ax, ax_rel):
        a.set_xscale("log")
    ax.set_yscale("log")
    q = (MODEL_BAND[0], 50.0, MODEL_BAND[1])

    def rp_median(n_p):                      # reference of the lower panel
        return model_percentiles(rp, n_p, (50.0,))[0]

    for d in (rp, ys):
        c = METHOD_COLOUR[d["method"]]
        grid = np.geomspace(d["n_p"].min(), d["n_p"].max(), N_GRID)
        lo, med, hi = model_percentiles(d, grid, q)
        ref_grid, ref_data = rp_median(grid), rp_median(d["n_p"])
        name = METHOD_NAME[d["method"]]
        b = np.median(d["beta"])

        ax.fill_between(grid, lo, hi, color=c, alpha=0.25, lw=0)
        ax.plot(grid, med, color=c, lw=1.4,
                label=fr"{name}, model: $\beta$ = {b:.3f}, $D$ = {1 / (1 - b):.3f}")
        if d["method"] == "ys":
            ax.errorbar(d["n_p"], d["mean"], yerr=d["std"], fmt="o", ms=2.5, color=c,
                        elinewidth=0.6, capsize=0, alpha=0.8, label=f"{name}, data")
            ax.hlines(d["mean"], d["n_p_lo"], d["n_p_hi"], color=c, lw=0.6, alpha=0.8)
        else:
            ax.plot(d["n_p"], d["mean"], "o", ms=2.5, color=c, label=f"{name}, data")

        ax_rel.fill_between(grid, 100 * (lo / ref_grid - 1), 100 * (hi / ref_grid - 1),
                            color=c, alpha=0.25, lw=0)
        ax_rel.plot(grid, 100 * (med / ref_grid - 1), color=c, lw=1.4)
        ax_rel.plot(d["n_p"], 100 * (d["mean"] / ref_data - 1), "o", ms=2.5, color=c)

    n_lo = min(rp["n_p"].min(), ys["n_p_lo"].min())
    n_hi = max(rp["n_p"].max(), ys["n_p_hi"].max())
    ax.set_xlim(n_lo / 1.04, n_hi * 1.04)
    ax.set_ylabel("measured length $L$ (km)")
    plain_log_axis(ax.yaxis, subs=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0))
    if legend:
        ax.legend(loc="lower right", fontsize=8, frameon=False)

    top = ax.secondary_xaxis(
        "top", functions=(loglog_map(ys["n_p"], ys["resolution"]),
                          loglog_map(ys["resolution"][::-1], ys["n_p"][::-1])),
    )
    top.set_xlabel(r"yardstick ruler $d$ (km)")
    plain_log_axis(top.xaxis, subs=(1.0, 1.5, 2.0, 3.0, 5.0))

    ax_rel.set_ylabel(r"$L/L_{\mathrm{RP\,model}} - 1$ (%)")
    ax_rel.set_xlabel(r"number of stations $n_p$ (yardstick: mean per ruler)")
    plain_log_axis(ax_rel.xaxis, subs=(1.0, 2.0, 3.0, 5.0, 7.0))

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
    p.add_argument("--ys-source", type=Path,
                   help="yardstick stage-1 <prefix>_pdfs.npz [default: the path recorded in --ys-fit]")
    p.add_argument("--output", type=Path,
                   help="figure file; the suffix sets the format [default: next to the fit "
                        "archives, <rp prefix>_<ys prefix>_fit.pdf]")
    p.add_argument("--legend", action="store_true", help="draw a legend in the upper panel")
    p.add_argument("--dpi", type=int, default=200, help="resolution of raster formats")
    args = p.parse_args(argv)

    rp = load_fit(args.rp_fit, args.combination, None)
    ys = load_fit(args.ys_fit, args.combination, args.ys_source)
    if rp["method"] != "rp" or ys["method"] != "ys":
        p.error("--rp-fit needs a random-points fit and --ys-fit a yardstick fit")
    if rp["tag"] != ys["tag"]:
        p.error(f"the archives hold different fits ({rp['tag']}, {ys['tag']}); use --combination")

    out = args.output
    if out is None:
        stems = [a.name.removesuffix(".npz").removesuffix("_mc_fit") for a in (args.rp_fit, args.ys_fit)]
        out = args.rp_fit.parent / f"{stems[0]}_{stems[1]}_fit.pdf"
    plot(rp, ys, out, args.dpi, args.legend)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
