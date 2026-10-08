"""CSV, NumPy and optional waveform readers with explicit units."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from .intervals import Intervals


def _channel(channel: int, count: int) -> None:
    """Validate a zero-based channel and list the available indices."""
    if not isinstance(channel, (int, np.integer)) or channel < 0 or channel >= count:
        raise ValueError(f"Invalid channel {channel}. Available channels: {', '.join(map(str, range(count))) or 'none'}")


def read_annotations(path: str | Path | pd.DataFrame | None) -> pd.DataFrame:
    """Read start,end,label blocks in seconds and validate their clock bounds."""
    if path is None:
        return pd.DataFrame(columns=["start", "end", "label"])
    table = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path)
    if not {"start", "end", "label"}.issubset(table.columns):
        raise ValueError("Annotations need start, end and label columns")
    table = table[["start", "end", "label"]].copy()
    table[["start", "end"]] = table[["start", "end"]].astype(float)
    if not np.isfinite(table[["start", "end"]].to_numpy()).all() or (table.end <= table.start).any():
        raise ValueError("Annotation bounds must be finite with end > start")
    table["label"] = table.label.astype(str)
    return table.sort_values("start").reset_index(drop=True)


def read_input(path: str | Path, *, input_kind: str = "signal", fs: float | None = None,
               units: str = "s", column: str | None = None,
               channel: int = 0) -> tuple[np.ndarray | Intervals, float | None, np.ndarray | None]:
    """Read a waveform or beat/RR CSV, returning data, rate and sample clock.

    CSV needs a header. Use --column for ambiguous files. EDF and WFDB
    readers are imported only when requested and require their optional extras.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if input_kind not in ("signal", "beats", "rr") or units not in ("s", "ms"):
        raise ValueError("Choose signal, beats or rr input and s or ms units")
    times = None
    run_id = None
    if suffix == ".edf":
        if input_kind != "signal":
            raise ValueError("EDF input is a waveform")
        try:
            import pyedflib
        except ImportError as exc:
            raise ImportError("EDF support requires cardiac-index[edf]") from exc
        with pyedflib.EdfReader(str(path)) as reader:
            _channel(channel, reader.signals_in_file)
            values = reader.readSignal(channel)
            fs = reader.getSampleFrequency(channel)
    elif suffix in (".hea", ".dat") or (suffix == "" and path.with_suffix(".hea").exists()):
        if input_kind != "signal":
            raise ValueError("WFDB input is a waveform")
        try:
            import wfdb
        except ImportError as exc:
            raise ImportError("WFDB support requires cardiac-index[wfdb]") from exc
        record_path = str(path.with_suffix(""))
        header = wfdb.rdheader(record_path)
        _channel(channel, header.n_sig)
        record = wfdb.rdrecord(record_path, channels=[channel])
        values, fs = record.p_signal[:, 0], float(record.fs)
    elif suffix == ".npy":
        values = np.load(path, allow_pickle=False)
        if values.ndim not in (1, 2):
            raise ValueError("NumPy input must have one or two dimensions")
        _channel(channel, values.shape[1] if values.ndim == 2 else 1)
        if values.ndim == 2:
            values = values[:, channel]
    elif suffix == ".csv":
        table = pd.read_csv(path)
        aliases = {"signal": ["signal", "ecg", "ppg", "value"],
                   "beats": ["t", "time", "beat", "beats"], "rr": ["rr", "RR", "ibi", "IBI"]}
        if column is None:
            matches = [c for c in aliases[input_kind] if c in table]
            usable = [c for c in table if c not in ("run", "run_id", "t", "time")]
            column = matches[0] if matches else (usable[0] if len(usable) == 1 else None)
        if column is None or column not in table:
            raise ValueError("Select an input CSV column with --column")
        values = table[column].to_numpy(float)
        time_col = next((c for c in ("t", "time") if c in table and c != column), None)
        if time_col:
            times = table[time_col].to_numpy(float) / (1000 if units == "ms" else 1)
        run_col = next((c for c in ("run", "run_id") if c in table), None)
        if run_col:
            run_id = table[run_col].to_numpy()
    else:
        raise ValueError("Input must be .csv, .npy, .edf or a WFDB record")
    values = np.asarray(values, float)
    if input_kind == "beats":
        return Intervals.from_beats(values / (1000 if units == "ms" else 1), run_id), None, None
    if input_kind == "rr":
        if times is not None:
            rr = values / (1000 if units == "ms" else 1)
            runs = np.zeros(len(rr), int) if run_id is None else np.r_[0, np.cumsum(run_id[1:] != run_id[:-1])]
            from .intervals import clean
            return Intervals(times, rr, clean(rr, runs), runs), None, None
        if run_id is not None:
            raise ValueError("RR CSV with run IDs also needs closing times in a t or time column")
        return Intervals.from_rr(values, units=units), None, None
    if fs is None and times is not None and len(times) > 1:
        fs = 1 / float(np.median(np.diff(times)))
    if fs is None:
        raise ValueError("Waveform input requires --fs or an embedded sampling rate")
    return values, fs, times
