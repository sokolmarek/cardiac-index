"""HPO-CLD task performance per trial, from the raw event logs (read-only archive, streamed with 7z).

The released CRR column is agreement of the rating with the design level, not performance (docs/datasets/HPO-CLD.md
§4); the event log holds the real answers. Per labelled trial (Low1..High3, the k-th Task trial of a level in time
order):
  follow_ok  ball-tracking answer correct (all levels; five choices, chance 0.2)
  solve_ok   arithmetic answer correct (Medium and High)
  spin_acc   fraction of beeps whose first trigger matched the spin direction, misses counted wrong (High)
  spin_rt    median latency of the first trigger (s)
  acc        mean of the sub-task scores present in the trial

    python scripts/iter8_hpocld_perf.py      # -> RUNS/iter8/hpocld_perf.parquet
"""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ZIP = Path.home() / "Datasets/CL/HPO-CLD/HPO-CLD.zip"
STORE = REPO / "data/processed/HPO-CLD/signals"
OUT = Path("runs/iter8/hpocld_perf.parquet")


def read_log(member: str) -> pd.DataFrame:
    raw = subprocess.run(["7z", "x", "-so", str(ZIP), member], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(raw), dtype=str)


def trials(ev: pd.DataFrame) -> list[dict]:
    ev = ev.assign(ts=pd.to_numeric(ev.event_time_stamp, errors="coerce")).sort_values("ts", kind="stable")
    ev = ev[ev.session_type == "Task"]
    starts = ev[(ev.event_name == "Start") & ev.task_name.isin(["Follow", "FollowSolve", "FollowSolveSpin"])]
    out, count = [], {}
    st = starts.ts.to_numpy()
    for i, r in enumerate(starts.itertuples()):
        nxt = st[i + 1] if i + 1 < len(st) else np.inf
        g = ev[(ev.ts >= r.ts) & (ev.ts < nxt)]
        lvl = r.cognitive_load_label
        count[lvl] = count.get(lvl, 0) + 1
        row = {"name": f"{lvl}{count[lvl]}", "t_start_us": r.ts}
        f = g[(g.event_name == "Confirm") & (g.task_name.str.lower() == "follow")]
        row["follow_ok"] = float((f.correct_response == f.user_response).iloc[0]) if len(f) else np.nan
        s = g[(g.event_name == "Confirm") & (g.task_name.str.lower() == "solve")]
        if len(s):
            a, b = pd.to_numeric(s.correct_response, errors="coerce"), pd.to_numeric(s.user_response, errors="coerce")
            row["solve_ok"] = float((a == b).iloc[0]) if a.notna().iloc[0] else float(
                (s.correct_response == s.user_response).iloc[0])
        bp = g[g.event_name == "Beep"].assign(ans=lambda d: pd.to_numeric(d.ans_time_stamp, errors="coerce"))
        if len(bp):
            accs, rts = [], []
            for t, bb in bp.groupby("ts"):
                resp = bb[bb.ans > 0].sort_values("ans")
                if resp.empty:
                    accs.append(0.0)
                    continue
                first = resp.iloc[0]
                accs.append(float(first.user_response.lower().startswith(str(first.correct_response).lower())))
                rts.append((first.ans - t) / 1e6)
            row["spin_acc"] = float(np.mean(accs))
            row["spin_rt"] = float(np.median(rts)) if rts else np.nan
            row["n_beeps"] = len(accs)
        out.append(row)
    return out


def main():
    rows = []
    for rj in sorted(STORE.glob("*/*/*/recording.json")):
        rec = str(rj.parent.relative_to(STORE))
        logs = [f["path"] for f in json.loads(rj.read_text()).get("raw_files", []) if "event_log" in f["path"]]
        if not logs:
            continue
        ev = pd.concat([read_log(m) for m in logs], ignore_index=True)
        for t in trials(ev):
            rows.append({"rec": rec, **t})
    d = pd.DataFrame(rows)
    d["acc"] = d[["follow_ok", "solve_ok", "spin_acc"]].mean(axis=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT, index=False)
    lv = d.name.str.extract(r"^(\D+)")[0]
    print(d.groupby(lv)[["follow_ok", "solve_ok", "spin_acc", "spin_rt", "acc"]].mean().round(3).to_string())
    print(len(d), "trials,", d.rec.nunique(), "recordings; trials per recording:",
          d.groupby("rec").size().value_counts().to_dict())


if __name__ == "__main__":
    main()
