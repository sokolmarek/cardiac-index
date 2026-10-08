"""Classic HRV comparators on the SAME cleaned intervals and windows as the index (never inputs to the index)."""
from __future__ import annotations

import numpy as np

from .intervals import Intervals, valid_segments


def hrv(iv: Intervals) -> dict:
    segs = [s for s in valid_segments(iv) if len(s) >= 2]
    rr = iv.rr[iv.valid] * 1000.0
    nan = {k: np.nan for k in ("hr", "hr_med", "rmssd", "sdnn", "sd1", "sd2", "sd1_sd2", "baevsky", "n_hrv")}
    if len(rr) < 8:
        return nan | {"n_hrv": len(rr)}
    diffs = np.concatenate([np.diff(iv.rr[s] * 1000.0) for s in segs]) if segs else np.empty(0)
    if len(diffs) < 5:
        return nan | {"n_hrv": len(rr)}
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    sdnn = float(np.std(rr, ddof=1))
    sd1 = rmssd / np.sqrt(2)
    sd2 = float(np.sqrt(max(2 * sdnn ** 2 - sd1 ** 2, 1e-6)))
    # Baevsky stress index: AMo / (2 * Mo * MxDMn), 50-ms histogram (AMo in %, Mo and MxDMn in s)
    bins = np.arange(np.floor(rr.min() / 50) * 50, rr.max() + 50, 50)
    h, edges = np.histogram(rr, bins=bins if len(bins) > 1 else 1)
    mo = (edges[np.argmax(h)] + 25) / 1000.0
    amo = 100.0 * h.max() / len(rr)
    mxdmn = max((rr.max() - rr.min()) / 1000.0, 0.01)
    return {"hr": 60000.0 / float(np.mean(rr)), "hr_med": 60000.0 / float(np.median(rr)), "rmssd": rmssd, "sdnn": sdnn, "sd1": sd1, "sd2": sd2,
            "sd1_sd2": sd1 / sd2, "baevsky": amo / (2 * mo * mxdmn), "n_hrv": len(rr)}
