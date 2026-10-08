"""Defensible cardiac signal processing (M1 milestone, plan 02 section 5).

Replaces the BOOTSTRAP-READY pilot's adaptive-threshold peak detector
(formerly `_estimate_hr_hrv` in `src/data/adapters/wesad.py` -- removed
during M1 red-team remediation once it was discovered WESAD had never
actually been switched over to this module despite the milestone report
claiming otherwise) with `neurokit2`-based, published-algorithm beat
detection, used by all three adapters (WESAD, ADABASE, AffectiveROAD)
and kept under strict, separate provenance:

- ECG -> R-peaks -> RR intervals -> HRV
- PPG -> systolic peaks -> pulse-to-pulse intervals -> PRV

AGENTS.md rule 5: ECG and PPG are distinct modalities; their derived
interval sequences are never treated as interchangeable, even though both
feed the same downstream feature names (mean_hr_bpm, rmssd_ms, ...) --
`CardiacWindowResult.source_modality` and `.detector` make the provenance
explicit on every single result, not just in a docstring.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import neurokit2 as nk
import numpy as np

CARDIAC_DETECTOR_VERSION = f"neurokit2=={nk.__version__}"


@dataclass
class CardiacWindowResult:
    source_modality: str  # "ECG" | "PPG"
    detector: str  # e.g. "neurokit2.ecg_peaks(method='neurokit')"
    detector_version: str
    sampling_rate_hz: float
    window_duration_s: float
    n_beats_raw: int  # beats found before artifact correction
    n_beats_after_correction: int
    rejected_beats: int  # n_beats_raw - n_beats_after_correction (>=0) or 0 if no correction applied
    artifact_corrected: bool
    usable_duration_s: float  # window_duration_s if signal accepted, 0.0 if rejected outright
    quality_score: float | None  # mean neurokit2 signal-quality index in [0,1], None if not computable
    mean_hr_bpm: float
    rmssd_ms: float
    sdnn_ms: float
    pnn50_pct: float | None
    qc_flag: str | None  # None if clean; else a short machine-readable reason
    # Sample indices of the detected beats:
    # exposing the indices lets the runner consume the SAME detection that
    # produced the counts instead of re-running the detector (C3 bishop on
    # 256 Hz PPG is ~45 s per pass — the double pass doubled the grid cost).
    # Dataclass defaults keep _empty_result and the parity test intact.
    peak_indices_raw: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    peak_indices_corrected: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))


def _empty_result(source_modality: str, detector: str, sampling_rate: float, duration_s: float, qc_flag: str) -> CardiacWindowResult:
    return CardiacWindowResult(
        source_modality=source_modality,
        detector=detector,
        detector_version=CARDIAC_DETECTOR_VERSION,
        sampling_rate_hz=sampling_rate,
        window_duration_s=duration_s,
        n_beats_raw=0,
        n_beats_after_correction=0,
        rejected_beats=0,
        artifact_corrected=False,
        usable_duration_s=0.0,
        quality_score=None,
        mean_hr_bpm=float("nan"),
        rmssd_ms=float("nan"),
        sdnn_ms=float("nan"),
        pnn50_pct=None,
        qc_flag=qc_flag,
    )


def _hrv_from_peaks(peak_indices: np.ndarray, sampling_rate: float) -> dict:
    """RR/PP-interval time-domain metrics via neurokit2.hrv_time. Returns
    NaN-filled dict (not a raised exception) if too few beats for a given
    metric -- neurokit2 itself does this; we do not paper over it further."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hrv = nk.hrv_time(peak_indices, sampling_rate=sampling_rate, show=False)
    row = hrv.iloc[0]
    return {
        "mean_hr_bpm": float(60000.0 / row["HRV_MeanNN"]) if np.isfinite(row.get("HRV_MeanNN", np.nan)) and row["HRV_MeanNN"] > 0 else float("nan"),
        "rmssd_ms": float(row["HRV_RMSSD"]) if "HRV_RMSSD" in row and np.isfinite(row["HRV_RMSSD"]) else float("nan"),
        "sdnn_ms": float(row["HRV_SDNN"]) if "HRV_SDNN" in row and np.isfinite(row["HRV_SDNN"]) else float("nan"),
        "pnn50_pct": float(row["HRV_pNN50"]) if "HRV_pNN50" in row and np.isfinite(row["HRV_pNN50"]) else None,
    }


# Clean-interval HRV (bootstrap-1, dataset review 2026-09-24 defect D5): wrist-PPG
# beat series survive Kubios correction with enough mis-detections that RMSSD comes out
# 230-600 ms (ECG ~40 ms). RMSSD/SDNN are therefore computed only from normal-to-normal
# intervals: 300-2000 ms and within MALIK_TOLERANCE of BOTH neighbours (Malik 20 % rule);
# RMSSD uses successive pairs of accepted intervals only. Too few clean intervals -> NaN.
MALIK_TOLERANCE = 0.20
MIN_CLEAN_FRACTION = 0.80
MIN_CLEAN_PAIRS = 10
NN_RANGE_MS = (300.0, 2000.0)


def clean_nn_hrv(nn_ms: np.ndarray, contiguous: np.ndarray | None = None) -> dict:
    """RMSSD/SDNN from NN intervals (ms). `contiguous[i]` (optional, len n-1) says whether
    intervals i and i+1 are adjacent beats (vendor IBI streams have gaps). Returns rmssd_ms,
    sdnn_ms (NaN when rejected), clean_fraction and n_pairs."""
    nn = np.asarray(nn_ms, dtype=float).ravel()
    n = nn.size
    if n < 3:
        return {"rmssd_ms": float("nan"), "sdnn_ms": float("nan"), "clean_fraction": 0.0, "n_pairs": 0}
    adj = np.ones(n - 1, bool) if contiguous is None else np.asarray(contiguous, bool)
    ok = np.isfinite(nn) & (nn >= NN_RANGE_MS[0]) & (nn <= NN_RANGE_MS[1])
    rel = np.abs(np.diff(nn)) / np.minimum(nn[:-1], nn[1:])
    step_ok = (rel <= MALIK_TOLERANCE) | ~adj          # a gap is not evidence against either beat
    ok[1:] &= step_ok
    ok[:-1] &= step_ok
    pairs = ok[:-1] & ok[1:] & adj
    d = np.diff(nn)[pairs]
    frac = float(ok.mean())
    good = frac >= MIN_CLEAN_FRACTION and d.size >= MIN_CLEAN_PAIRS
    return {"rmssd_ms": float(np.sqrt(np.mean(d ** 2))) if good else float("nan"),
            "sdnn_ms": float(np.std(nn[ok], ddof=1)) if good else float("nan"),
            "clean_fraction": frac, "n_pairs": int(d.size)}


def _apply_clean_hrv(hrv: dict, peaks: np.ndarray, sampling_rate: float, qc_flag: str | None):
    """Replace Kubios-path RMSSD/SDNN by the clean-interval values; NaN them on any
    implausible flag. Returns (hrv, qc_flag)."""
    c = clean_nn_hrv(np.diff(peaks) / sampling_rate * 1000.0) if len(peaks) > 3 else \
        {"rmssd_ms": float("nan"), "sdnn_ms": float("nan"), "clean_fraction": 0.0, "n_pairs": 0}
    hrv = dict(hrv, rmssd_ms=c["rmssd_ms"], sdnn_ms=c["sdnn_ms"])
    if qc_flag is None and not np.isfinite(c["rmssd_ms"]):
        qc_flag = "hrv_insufficient_clean_intervals"
    if qc_flag is not None:
        hrv["rmssd_ms"], hrv["sdnn_ms"] = float("nan"), float("nan")
    if qc_flag == "implausible_hr":
        hrv["mean_hr_bpm"] = float("nan")
    return hrv, qc_flag


def process_ecg_window(
    signal: np.ndarray, sampling_rate: float, min_bpm: float = 40.0, max_bpm: float = 220.0,
) -> CardiacWindowResult:
    """R-peak detection (neurokit2 default 'neurokit' method, a
    Pan-Tompkins-family algorithm) + Kubios-style artifact/ectopic
    correction + HRV time-domain metrics. Never conflated with PPG (see
    module docstring)."""
    detector = "neurokit2.ecg_peaks(method='neurokit')"
    signal = np.asarray(signal, dtype=float).ravel()
    duration_s = len(signal) / sampling_rate if sampling_rate > 0 else 0.0
    min_beats_needed = 3  # HRV_RMSSD/SDNN need >=2 successive intervals, i.e. >=3 beats
    if len(signal) < sampling_rate * 2 or not np.all(np.isfinite(signal)) or np.std(signal) == 0:
        return _empty_result("ECG", detector, sampling_rate, duration_s, "window_too_short_or_flat")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cleaned = nk.ecg_clean(signal, sampling_rate=sampling_rate, method="neurokit")
            _, info = nk.ecg_peaks(cleaned, sampling_rate=sampling_rate, method="neurokit")
        raw_peaks = np.asarray(info["ECG_R_Peaks"])
    except Exception as exc:  # neurokit2 can raise on pathological input; record, don't crash the pipeline
        return _empty_result("ECG", detector, sampling_rate, duration_s, f"detector_exception:{type(exc).__name__}")

    if len(raw_peaks) < min_beats_needed:
        return _empty_result("ECG", detector, sampling_rate, duration_s, "insufficient_beats")

    corrected_peaks, artifact_corrected = _fix_peaks(raw_peaks, sampling_rate)
    mean_hr_raw = 60.0 * sampling_rate * (len(corrected_peaks) - 1) / max(corrected_peaks[-1] - corrected_peaks[0], 1) if len(corrected_peaks) > 1 else float("nan")

    quality_score = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quality = nk.ecg_quality(cleaned, rpeaks=raw_peaks, sampling_rate=sampling_rate, method="templatematch")
        # templatematch is correlation-like and can dip below 0; the column is documented as [0, 1]
        quality_score = float(np.clip(np.nanmean(quality), 0.0, 1.0)) if len(quality) else None
    except Exception:
        quality_score = None  # quality index is best-effort, not required for the core result

    qc_flag = None
    if not np.isfinite(mean_hr_raw) or not (min_bpm <= mean_hr_raw <= max_bpm):
        qc_flag = "implausible_hr"

    hrv = _hrv_from_peaks(corrected_peaks, sampling_rate) if len(corrected_peaks) >= min_beats_needed else {
        "mean_hr_bpm": float("nan"), "rmssd_ms": float("nan"), "sdnn_ms": float("nan"), "pnn50_pct": None,
    }
    if qc_flag is None and not (min_bpm <= hrv["mean_hr_bpm"] <= max_bpm):
        qc_flag = "implausible_hr"
    if qc_flag is None:
        qc_flag = _implausible_hrv_flag(hrv["rmssd_ms"], hrv["sdnn_ms"])
    hrv, qc_flag = _apply_clean_hrv(hrv, corrected_peaks, sampling_rate, qc_flag)

    return CardiacWindowResult(
        source_modality="ECG",
        detector=detector,
        detector_version=CARDIAC_DETECTOR_VERSION,
        sampling_rate_hz=sampling_rate,
        window_duration_s=duration_s,
        n_beats_raw=int(len(raw_peaks)),
        n_beats_after_correction=int(len(corrected_peaks)),
        rejected_beats=int(max(len(raw_peaks) - len(corrected_peaks), 0)),
        artifact_corrected=artifact_corrected,
        usable_duration_s=duration_s,
        quality_score=quality_score,
        mean_hr_bpm=hrv["mean_hr_bpm"],
        rmssd_ms=hrv["rmssd_ms"],
        sdnn_ms=hrv["sdnn_ms"],
        pnn50_pct=hrv["pnn50_pct"],
        qc_flag=qc_flag,
        peak_indices_raw=raw_peaks,
        peak_indices_corrected=corrected_peaks,
    )


def process_ppg_window(
    signal: np.ndarray, sampling_rate: float, min_bpm: float = 40.0, max_bpm: float = 220.0,
    clean_method: str | None = "elgendi", peak_method: str = "elgendi",
    correction: bool = True,
) -> CardiacWindowResult:
    """Systolic-peak detection (neurokit2 'elgendi' method, published for
    wearable PPG) + the same artifact-correction/HRV(PRV) pipeline as ECG,
    but always labeled source_modality='PPG' -- pulse-to-pulse intervals
    are PRV, not HRV, even though the feature names are shared for
    modeling convenience (AGENTS.md rule 5). Parameters (NVM-P001 spec
    model_and_baselines R3): clean_method (None = raw, no cleaning),
    peak_method, correction (Kubios-style _fix_peaks); the defaults
    reproduce the incumbent bootstrap-0 path exactly."""
    detector = f"neurokit2.ppg_peaks(method='{peak_method}')"
    signal = np.asarray(signal, dtype=float).ravel()
    duration_s = len(signal) / sampling_rate if sampling_rate > 0 else 0.0
    min_beats_needed = 3
    if len(signal) < sampling_rate * 2 or not np.all(np.isfinite(signal)) or np.std(signal) == 0:
        return _empty_result("PPG", detector, sampling_rate, duration_s, "window_too_short_or_flat")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cleaned = signal if clean_method is None else nk.ppg_clean(
                signal, sampling_rate=sampling_rate, method=clean_method)
            _, info = nk.ppg_peaks(cleaned, sampling_rate=sampling_rate, method=peak_method)
        raw_peaks = np.asarray(info["PPG_Peaks"])
    except Exception as exc:
        return _empty_result("PPG", detector, sampling_rate, duration_s, f"detector_exception:{type(exc).__name__}")

    if len(raw_peaks) < min_beats_needed:
        return _empty_result("PPG", detector, sampling_rate, duration_s, "insufficient_beats")

    if correction:
        corrected_peaks, artifact_corrected = _fix_peaks(raw_peaks, sampling_rate)
    else:
        corrected_peaks, artifact_corrected = raw_peaks, False
    mean_hr_raw = 60.0 * sampling_rate * (len(corrected_peaks) - 1) / max(corrected_peaks[-1] - corrected_peaks[0], 1) if len(corrected_peaks) > 1 else float("nan")

    qc_flag = None
    if not np.isfinite(mean_hr_raw) or not (min_bpm <= mean_hr_raw <= max_bpm):
        qc_flag = "implausible_hr"

    hrv = _hrv_from_peaks(corrected_peaks, sampling_rate) if len(corrected_peaks) >= min_beats_needed else {
        "mean_hr_bpm": float("nan"), "rmssd_ms": float("nan"), "sdnn_ms": float("nan"), "pnn50_pct": None,
    }
    if qc_flag is None and not (min_bpm <= hrv["mean_hr_bpm"] <= max_bpm):
        qc_flag = "implausible_hr"
    if qc_flag is None:
        qc_flag = _implausible_hrv_flag(hrv["rmssd_ms"], hrv["sdnn_ms"])
    hrv, qc_flag = _apply_clean_hrv(hrv, corrected_peaks, sampling_rate, qc_flag)

    return CardiacWindowResult(
        source_modality="PPG",
        detector=detector,
        detector_version=CARDIAC_DETECTOR_VERSION,
        sampling_rate_hz=sampling_rate,
        window_duration_s=duration_s,
        n_beats_raw=int(len(raw_peaks)),
        n_beats_after_correction=int(len(corrected_peaks)),
        rejected_beats=int(max(len(raw_peaks) - len(corrected_peaks), 0)),
        artifact_corrected=artifact_corrected,
        usable_duration_s=duration_s,
        quality_score=None,  # neurokit2 has no standalone PPG quality index as reliable as ecg_quality; not invented
        mean_hr_bpm=hrv["mean_hr_bpm"],
        rmssd_ms=hrv["rmssd_ms"],
        sdnn_ms=hrv["sdnn_ms"],
        pnn50_pct=hrv["pnn50_pct"],
        qc_flag=qc_flag,
        peak_indices_raw=raw_peaks,
        peak_indices_corrected=corrected_peaks,
    )


def _implausible_hrv_flag(rmssd_ms: float, sdnn_ms: float, max_plausible_ms: float = 300.0) -> str | None:
    """Beyond ~300ms, RMSSD/SDNN over a short window is not a physiologically
    plausible resting-to-moderate-activity value -- it is a signature of
    garbage beat detection (e.g. peak-picking noise) rather than real HRV.
    Found via a test that fed pure noise into process_ecg_window and got a
    'clean' (qc_flag=None) result despite RMSSD=1382ms/SDNN=981ms -- a real
    gap the mean_hr-only plausibility check did not catch."""
    if np.isfinite(rmssd_ms) and rmssd_ms > max_plausible_ms:
        return "implausible_hrv"
    if np.isfinite(sdnn_ms) and sdnn_ms > max_plausible_ms:
        return "implausible_hrv"
    return None


def _fix_peaks(peaks: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, bool]:
    """Kubios-style ectopic/artifact correction via neurokit2.signal_fixpeaks.
    Falls back to the uncorrected peak set (artifact_corrected=False) if
    the correction step itself fails -- a failed correction must not
    silently masquerade as a clean one."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, corrected = nk.signal_fixpeaks(peaks, sampling_rate=sampling_rate, method="Kubios")
        corrected = np.asarray(corrected, dtype=int)
        corrected = corrected[(corrected >= 0)]
        if len(corrected) == 0:
            return peaks, False
        return corrected, True
    except Exception:
        return peaks, False
