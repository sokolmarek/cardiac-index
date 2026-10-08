"""Beat-level streams + windows of several lengths (src/cardiac_index/stream.py).

    TMPDIR=runs/tmp nice -n 15 python scripts/run_stream.py \
        --tag stream --windows 5 15 30 60 [--workers 4] [CORPUS ...]

Output (RUNS = runs):
    stream_beats/<corpus>.parquet, stream_beats/<corpus>__spans.parquet   (beat tables, for trajectory analyses)
    benchmark/<tag>/W<W>/<corpus>.parquet                                 (window rows, eval_suite-compatible)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import zlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import benchmark as B, stream as S  # noqa: E402

RUNS = Path("runs")
BEAT_COLS = ["rec", "t", "rr", "valid", "seg", "u0", "u8", "nll0", "nll8"]


def _units(corpus, recs, cfg):
    sp = B._unit_spans(corpus, recs, cfg)
    if sp.empty or not (sp.role == "calib").any():
        return []
    if cfg.get("unit") != "session":
        return [("all", sp, sp[sp.role == "calib"])]
    first = sp[sp.role == "calib"].sort_values(["session", "rec", "t0"]).session.iloc[0]
    out = []
    for s, g in sp.groupby("session"):
        if (g.role == "calib").any():
            out.append((s, g, g[g.role == "calib"]))
        elif cfg.get("fallback") == "participant":
            out.append((s, g, sp[(sp.session == first) & (sp.role == "calib")]))
    return out


def _job(corpus, participant, recs, chans, cfg, Ws, calib_s, calib_mode="protocol", prior=None):
    warnings.simplefilter("ignore")
    beats_out, spans_out, wins = [], [], {W: [] for W in Ws}
    all_units = _units(corpus, recs, cfg)
    for uname, g, calib in all_units:
        ident = {"corpus": corpus, "participant": participant, "unit": f"{participant}/{uname}",
                 "calib_borrowed": bool(not (g.role == "calib").any())}
        if calib_mode == "protocol":
            gen = S.unit_streams(corpus, g, calib.sort_values(["rec", "t0"]), chans, calib_s, prior=prior)
        elif calib_mode == "other_session":
            # calibrate once, reuse later: the baseline of the participant's other session; this session's own
            # baseline becomes ordinary rest negatives
            others = [cc for u2, g2, cc in all_units if u2 != uname and (g2.role == "calib").any()]
            if not others or not (g.role == "calib").any():
                continue
            gen = S.unit_streams(corpus, g.assign(role=g.role.replace({"calib": "rest"})),
                                 others[0].sort_values(["rec", "t0"]), chans, calib_s, single_fold=True)
        else:
            gen = S.unit_streams_auto(corpus, g, chans, calib_mode, seed=zlib.crc32(participant.encode()),
                                      prior=prior)
        for beats, spans in gen:
            meta = {k: beats[k].iloc[0] for k in ("channel", "modality", "site", "fold", "n_folds", "calib_s_used")}
            beats_out.append(beats[BEAT_COLS + ["center", "scale"]].assign(**ident, **meta))
            spans_out.append(spans.assign(**ident))
            for W in Ws:
                wins[W] += [r | ident | meta for r in S.window_rows(beats, spans, W, prior=prior)]
    return beats_out, spans_out, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--windows", type=float, nargs="+", default=[5, 15, 30, 60])
    ap.add_argument("--calib-s", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-beats", action="store_true")
    ap.add_argument("--prior", action="store_true",
                    help="shrink the calibration toward a leave-one-dataset-out population prior (runs/priors.pkl)")
    ap.add_argument("--calib-mode", default="protocol", choices=["protocol", "calmest", "calm2", "first", "random", "other_session",
                                                          "restlike", "restlike_calm"],
                    help="reference segment: protocol baseline, or label-free automatic choices (baseline-free)")
    a = ap.parse_args()
    conds = B.load_conditions()
    chans_cfg = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
    bdir = RUNS / "stream_beats"
    bdir.mkdir(parents=True, exist_ok=True)
    for corpus in a.corpora or list(conds):
        cfg = conds[corpus]
        recs = sorted(p.parent.relative_to(B.STORE / corpus / "signals")
                      for p in (B.STORE / corpus / "signals").glob("*/*/*/recording.json"))
        units: dict[str, list[str]] = {}
        for r in recs:
            units.setdefault(r.parts[0], []).append(str(r))
        t0 = time.time()
        prior = None
        if a.prior or a.calib_mode.startswith("restlike"):
            import pickle
            with open(RUNS / "priors.pkl", "rb") as fh:
                sys.path.insert(0, str(REPO / "scripts"))
                import xeval as X
                prior = S.combine_prior(pickle.load(fh), exclude=corpus, donor=X.donor)   # whole family left out
        beats, spans, wins = [], [], {W: [] for W in a.windows}
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(_job, corpus, u, rs, chans_cfg[corpus], cfg, a.windows, a.calib_s, a.calib_mode, prior)
                    for u, rs in units.items()]
            for f in as_completed(futs):
                try:
                    b, s, w = f.result()
                except Exception as exc:
                    print(f"  {corpus}: unit failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    continue
                beats += b
                spans += s
                for W in a.windows:
                    wins[W] += w[W]
        if beats and not a.no_beats:
            pd.concat(beats, ignore_index=True).to_parquet(bdir / f"{corpus}.parquet", index=False)
            sp = pd.concat(spans, ignore_index=True)
            sp["level"] = pd.to_numeric(sp["level"], errors="coerce")
            sp.to_parquet(bdir / f"{corpus}__spans.parquet", index=False)
        for W in a.windows:
            df = pd.DataFrame(wins[W])
            if len(df):
                out = RUNS / "benchmark" / a.tag / f"W{int(W)}"
                out.mkdir(parents=True, exist_ok=True)
                df["level"] = pd.to_numeric(df["level"], errors="coerce")
                df.to_parquet(out / f"{corpus}.parquet", index=False)
        print(f"{corpus}: {len(units)} participants, windows " +
              ", ".join(f"W{int(W)}={len(wins[W])}" for W in a.windows) + f", {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
