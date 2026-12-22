#!/usr/bin/env bash
# Main benchmark and revision checks, starting from saved beat streams (see README.md).
# Outputs go to runs/ and reports/ next to this file.
#
#     bash run_all.sh            # main benchmark (several hours); logs in $RUNS/logs/
#     bash run_all.sh numbers    # refresh the main benchmark summary
#     bash run_all.sh revision   # manuscript sensitivity checks after the main benchmark
#     bash run_all.sh external   # external evaluation after the main benchmark (see external/README.md)
set -euo pipefail
cd "$(dirname "$0")"
RUNS=runs
export TMPDIR=${TMPDIR:-$RUNS/tmp}
L=$RUNS/logs
PY=${PY:-python}
mkdir -p "$L" "$TMPDIR"

run() {   # run NAME CMD...: one step, its own log, fails loudly
    local name=$1
    shift
    echo "[$(date +%T)] start $name"
    if nice -n 10 "$@" > "$L/$name.log" 2>&1; then
        echo "[$(date +%T)] done  $name"
    else
        echo "[$(date +%T)] FAILED $name (see $L/$name.log)"
        return 1
    fi
}

windows() {
    run iter6c_windows $PY scripts/iter6_windows.py --tag iter6c --windows 10 15 30 60 90 120 --workers 8
}

baselines() {   # short baselines with and without the population prior; label-free reference choices
    for cs in 30 60 90; do
        run "short$cs" $PY scripts/run_stream.py --tag "short$cs" --windows 30 60 --calib-s "$cs" --no-beats --workers 4
        run "short${cs}_prior" $PY scripts/run_stream.py --tag "short${cs}_prior" --windows 30 60 --calib-s "$cs" \
            --no-beats --workers 4 --prior
    done
    for m in calmest calm2 first random other_session; do
        run "bf_$m" $PY scripts/run_stream.py --tag "bf_$m" --windows 30 60 --calib-mode "$m" --no-beats --workers 4
    done
}

online() {
    run online $PY scripts/run_online.py --taus 10 30 60 --smooth 20 --workers 4
    run online_raw $PY scripts/run_online.py --taus 10 30 60 --smooth 0 --root online_raw --workers 4
    for t in 10 30 60; do
        run "dyn_$t" $PY scripts/dynamics.py --tau "$t" --out "reports/paper/dynamics_tau$t.md"
        run "dyn_${t}_rest" $PY scripts/dynamics.py --tau "$t" --thr rest --out "reports/paper/dynamics_tau${t}_rest.md"
    done
    for t in 10 30 60; do
        run "smoothing_$t" $PY scripts/iter9_smoothing.py --tau "$t" --workers 4
    done
}

iter7() {
    run iter7_data $PY scripts/iter7_data.py --windows 10 30 60 120 --workers 4
    run iter7_predict $PY scripts/iter7_predict.py --window 30
    run iter7_misc $PY scripts/iter7_misc.py --window 30
    run iter7_probe $PY scripts/iter7_probe.py --window 30
    run iter7_states $PY scripts/iter7_states.py --window 30
    run iter7_traj $PY scripts/iter7_traj.py --window 30
    run iter7_pat_30 $PY scripts/iter7_pat.py --window 30
    run iter7_pat_60 $PY scripts/iter7_pat.py --window 60
    run iter7_checks $PY scripts/iter7_checks.py
    run iter7_latency $PY scripts/iter7_latency.py --windows 10 30
    run iter7_scoring $PY scripts/iter7_scoring.py --windows 30 60 120
    run iter7_scoring_paper $PY scripts/iter7_scoring.py --paper --windows 10 30 60 120
    run iter7_selfreport $PY scripts/iter7_selfreport.py --window 30
    run iter7_selfreport_paper30 $PY scripts/iter7_selfreport.py --paper --window 30
    run iter7_selfreport_paper60 $PY scripts/iter7_selfreport.py --paper --window 60
    run iter8_blocks $PY scripts/iter8_blocks.py --windows 10 30
    run iter8_curve $PY scripts/iter8_curve.py
    run iter8_efficiency $PY scripts/iter8_efficiency.py
    run iter8_map $PY scripts/iter8_map.py --window 30
    run iter8_affect $PY scripts/iter8_affect.py
}

screens() {
    run screen2 $PY scripts/iter6_eval.py --tag paper3 --windows 10 15 30 60 90 120 \
        --cands I_KSA S1 Sr2 'r2:*' 'w*:K+D+S' 'stouffer:*' 'rs|*' 'f:*' --out screen2
    run beyond_hr $PY scripts/iter8_beyond_hr.py --windows 10 15 30 60 90 120
    run tiles_score $PY scripts/iter8_tiles.py --stage score index --workers 6
    run tiles_analyse $PY scripts/iter8_tiles.py --stage analyse
    run sim $PY scripts/simulate_ipfm.py --n-persons 200 --workers 4 --seed 20260926
}

numbers() {
    run numbers $PY scripts/paper_numbers.py
}

external() {
    run ext_development $PY scripts/ext_validation.py development
    run ext_selftest $PY scripts/ext_validation.py selftest
    run ext_thresholds $PY scripts/ext_report.py thresholds
    for d in MIST AutonomicAging; do
        run "ext_beats_$d" $PY scripts/ext_validation.py beats "$d"
        run "ext_windows_$d" $PY scripts/ext_validation.py windows "$d"
        run "ext_report_$d" $PY scripts/ext_report.py "$d"
    done
    for w in 30 60; do
        run "ext_posthoc_$w" $PY scripts/ext_posthoc.py "$w"
    done
    # post hoc: bridge the gaps left by invalid samples
    mkdir -p runs/external_bridged
    cp runs/external/thresholds.json runs/external_bridged/
    export EXT_ROOT=runs/external_bridged EXT_BRIDGE=1
    run ext_bridged_beats $PY scripts/ext_validation.py beats MIST
    run ext_bridged_windows $PY scripts/ext_validation.py windows MIST
    run ext_bridged_report $PY scripts/ext_report.py MIST
}

case "${1:-all}" in
    numbers) numbers ;;
    external) external ;;
    revision)
        run revision_audit "$PY" scripts/revision_audit.py
        for w in 10 15 30 60 90 120; do
            run "revision_nested_$w" "$PY" scripts/revision_nested.py "$w"
        done
        run revision_rates "$PY" scripts/revision_rates.py "$RUNS"
        ;;
    all)
        windows & pw=$!
        baselines & pb=$!
        online & po=$!
        wait $pw
        run build $PY scripts/paper_numbers.py --build --only cohort
        run multimodal $PY scripts/iter9_multimodal.py --tag paper3
        iter7 & p7=$!
        screens & ps=$!
        wait $pb
        wait $po
        wait $p7
        wait $ps
        numbers
        echo "[$(date +%T)] all done"
        ;;
    *) echo "unknown stage $1"; exit 2 ;;
esac
