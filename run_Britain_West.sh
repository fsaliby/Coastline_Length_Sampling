#!/usr/bin/env bash
set -euo pipefail

# Run from the directory containing the Python scripts and the input file.
# Usage: bash run_Britain_West.sh [all|measure|fit|figures]

# ---------------------------------------------------------------- Configuration
PYTHON=${PYTHON:-python3}
NAME=Britain_West
INPUT="${NAME}.txt"
OUT="${NAME}_results"
FIG_DIR="$OUT/figures"
SEED=20261127
N_EXPLORATORY_RP=100000
N_EXPLORATORY_YS=10000
N_PRODUCTION=1000000
NP_MIN=20
NP_MAX=200
PIVOT=120
BINS=100
CHUNK=1048576

# Options shared by both measurement methods.
RUN_COMMON=(
    --input-file "$INPUT" --input-format latlon --topology open
    --interpolation linear --quad-order 10 --subdivisions 1
    --map-tol 1e-6 --engine numba --n-jobs -1
    --chunk-elements "$CHUNK" --n-bins "$BINS"
    --seed "$SEED" --output-dir "$OUT"
)
RP_COMMON=(--method rp --rp-sweep nested --save-samples --uniform-in arc)
YS_COMMON=(--method ys --ys-seeds common --ys-walker polyline
           --end-policy merge --map-max-nodes 2000000)
FIT_COMMON=(
    --fit nonlinear --weights none --seed "$SEED"
    --np-min "$NP_MIN" --np-max "$NP_MAX"
    --nonlinear-solver profile --pivot "$PIVOT" --beta-xtol 1.0e-8
    --output-bins "$BINS" --joint-bins "$BINS" --hist-tail 0
    --chunk-elements "$CHUNK" --output-dir "$OUT"
)

# ---------------------------------------------------------------- Archive paths
pdfs_path() {
    local prefix="${NAME}_${1}_${2}"
    printf '%s/%s/%s_pdfs.npz\n' "$OUT" "$prefix" "$prefix"
}

# Accept either flat or prefix-directory fit output layouts.
fit_path() {
    local prefix="${NAME}_${1}_${2}"
    local flat="$OUT/${prefix}_mc_fit.npz"
    local nested="$OUT/$prefix/${prefix}_mc_fit.npz"
    if [[ -f "$flat" && -f "$nested" ]]; then
        printf 'Ambiguous fit archive: %s and %s\n' "$flat" "$nested" >&2
        return 1
    elif [[ -f "$flat" ]]; then
        printf '%s\n' "$flat"
    elif [[ -f "$nested" ]]; then
        printf '%s\n' "$nested"
    else
        printf 'Missing fit archive: %s (or %s)\n' "$flat" "$nested" >&2
        return 1
    fi
}

require_file() {
    [[ -f "$1" ]] || { printf 'Missing input: %s\n' "$1" >&2; return 1; }
}

# ---------------------------------------------------------------- Measurements
measure() {
    require_file "$INPUT"
    echo '=== Exploratory measurements ==='
    "$PYTHON" coastline_run.py "${RUN_COMMON[@]}" "${RP_COMMON[@]}" \
        --rp-start 5 --rp-stop 1000 --rp-step 1 \
        --n-realisations "$N_EXPLORATORY_RP" --prefix "${NAME}_RP_exploratory"

    "$PYTHON" coastline_run.py "${RUN_COMMON[@]}" "${YS_COMMON[@]}" \
        --ys-start 3.71 --ys-stop 260.0 --ys-num 80 \
        --n-realisations "$N_EXPLORATORY_YS" --prefix "${NAME}_YS_exploratory"

    echo '=== Production measurements ==='
    "$PYTHON" coastline_run.py "${RUN_COMMON[@]}" "${RP_COMMON[@]}" \
        --rp-spacing log --rp-start "$NP_MIN" --rp-stop "$NP_MAX" \
        --rp-per-decade 19 --n-realisations "$N_PRODUCTION" \
        --prefix "${NAME}_RP_production"

    "$PYTHON" coastline_run.py "${RUN_COMMON[@]}" "${YS_COMMON[@]}" \
        --ys-start 13.71 --ys-stop 74.756 --ys-num 20 \
        --n-realisations "$N_PRODUCTION" --prefix "${NAME}_YS_production"
}

# ------------------------------------------------------------------------ Fits
fit() {
    local method curves input
    local -a extra
    require_file "$(pdfs_path RP production)"
    require_file "$(pdfs_path YS production)"
    for curves in realisation samples; do
        extra=()
        if [[ "$curves" == samples ]]; then
            extra=(--n-sim "$N_PRODUCTION")
        fi
        for method in RP YS; do
            echo "=== Fit: $method / $curves ==="
            input=$(pdfs_path "$method" production)
            "$PYTHON" coastline_mc_fit.py "${FIT_COMMON[@]}" \
                --input "$input" --curves "$curves" "${extra[@]}" \
                --prefix "${NAME}_${method}_${curves}"
        done
    done
}

# ---------------------------------------------------------------------- Figures
figures() {
    local rp_exp ys_exp rp_production ys_production rp_real ys_real rp_samples ys_samples method stage input
    rp_exp=$(pdfs_path RP exploratory)
    ys_exp=$(pdfs_path YS exploratory)
    rp_production=$(pdfs_path RP production)
    ys_production=$(pdfs_path YS production)
    for input in "$rp_exp" "$ys_exp" "$rp_production" "$ys_production"; do
        require_file "$input"
    done
    rp_real=$(fit_path RP realisation)
    ys_real=$(fit_path YS realisation)
    rp_samples=$(fit_path RP samples)
    ys_samples=$(fit_path YS samples)
    mkdir -p "$FIG_DIR"
    echo '=== Figures ==='

    # Full-range comparison and local dimension: motivates the fit window.
    "$PYTHON" fig_length_scale_compare.py \
        --rp "$rp_exp" --ys "$ys_exp" \
        --np-window "$NP_MIN" "$NP_MAX" --local-d rp \
        --output "$FIG_DIR/length_scale_compare.pdf"

    # Fits and their joint/marginal distributions: correlated campaigns.
    local -a real_fits=(--rp-fit "$rp_real" --ys-fit "$ys_real")
    "$PYTHON" fig_fit_compare.py "${real_fits[@]}" --ys-source "$ys_production" \
        --output "$FIG_DIR/fit_compare.pdf"
    "$PYTHON" fig_D_distribution.py "${real_fits[@]}" --bins "$BINS" \
        --output "$FIG_DIR/D_distribution.pdf"

    # Isolate the effect of cross-resolution correlations.
    "$PYTHON" fig_D_correlation.py \
        --rp "$rp_samples" "$rp_real" --ys "$ys_samples" "$ys_real" \
        --bins "$BINS" --output "$FIG_DIR/D_correlation.pdf"

    "$PYTHON" fig_length_pdfs.py \
    --rp "$rp_production" \
    --ys "$ys_production" \
    --np min 86 max \
    --output "$FIG_DIR/length_pdfs.pdf"
}

# ------------------------------------------------------------------------ Main
case "${1:-all}" in
    all)     measure; fit; figures ;;
    measure) measure ;;
    fit)     fit ;;
    figures) figures ;;
    -h|--help) echo "Usage: $0 [all|measure|fit|figures]" ;;
    *) echo "Usage: $0 [all|measure|fit|figures]" >&2; exit 2 ;;
esac
