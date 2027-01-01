#!/bin/bash
# Runs fuzz targets in the environment it is called in: the fuzz image (one
# target a container, ci/fuzz-release.sh) or CI's fuzz job.
#
#   fuzz/run.sh run <seconds> [target…]   fuzz each target for that long
#   fuzz/run.sh cmin [target…]            minimise each target's corpus
#
# Targets default to every line of fuzz/targets, which also gives each one's
# seeds and longest input. A target reads fuzz/corpus/<target> (kept),
# fuzz/seeds/<seeds> and fuzz/regressions/<target> (committed crash inputs).
# FUZZ_CARGO_ARGS goes to cargo-fuzz before the target (CI:
# --no-default-features); FUZZ_TOOLCHAIN is the pinned nightly.
# FUZZ_LSAN_SUPPRESSIONS: see below.
#
# The target triple is named: a prebuilt cargo-fuzz is a musl build and
# defaults --target to its own triple, where a sanitizer cannot link.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:?run or cmin}
shift
if [ "$MODE" = run ]; then
    SECONDS_EACH=${1:?seconds per target}
    shift
fi
TOOLCHAIN=${FUZZ_TOOLCHAIN:-nightly-2026-12-28}
# FUZZ_LSAN_SUPPRESSIONS (CI: fuzz/lsan-system.supp) names leaks in system
# libraries to leave out; the path is made absolute for the fuzz binary.
if [ -n "${FUZZ_LSAN_SUPPRESSIONS:-}" ]; then
    export LSAN_OPTIONS="suppressions=$(realpath "$FUZZ_LSAN_SUPPRESSIONS")${LSAN_OPTIONS:+:$LSAN_OPTIONS}"
fi
# The engine as one unit (cargo-fuzz's default), instrumented, does not compile
# in 10 GB.
UNITS=32
read -ra EXTRA <<< "${FUZZ_CARGO_ARGS:-}"
LIST=fuzz/targets

field() { # target column
    awk -v t="$1" -v c="$2" '!/^#/ && $1 == t { print $c; found = 1 } END { exit !found }' "$LIST" \
        || { echo "fuzz/run.sh: no target $1 in $LIST" >&2; exit 1; }
}
if [ $# -gt 0 ]; then
    TARGETS=("$@")
else
    mapfile -t TARGETS < <(awk '!/^#/ && NF { print $1 }' "$LIST")
fi

for t in "${TARGETS[@]}"; do
    seeds=$(field "$t" 2)
    max_len=$(field "$t" 3)
    mkdir -p "fuzz/corpus/$t" "fuzz/seeds/$seeds" "fuzz/regressions/$t"
    case $MODE in
        run)
            echo "== $t: ${SECONDS_EACH}s from fuzz/seeds/$seeds"
            cargo "+$TOOLCHAIN" fuzz run -O --codegen-units "$UNITS" --target x86_64-unknown-linux-gnu "${EXTRA[@]}" "$t" \
                "fuzz/corpus/$t" "fuzz/seeds/$seeds" "fuzz/regressions/$t" -- \
                -max_total_time="$SECONDS_EACH" -max_len="$max_len" \
                -rss_limit_mb=4096 -timeout=60 -print_final_stats=1
            ;;
        cmin)
            echo "== $t: minimising fuzz/corpus/$t"
            cargo "+$TOOLCHAIN" fuzz cmin -O --codegen-units "$UNITS" --target x86_64-unknown-linux-gnu "${EXTRA[@]}" "$t" \
                "fuzz/corpus/$t" -- -max_len="$max_len" -rss_limit_mb=4096 -timeout=60
            ;;
        *)
            echo "fuzz/run.sh: run or cmin, not $MODE" >&2
            exit 2
            ;;
    esac
done
