"""Full PPG missing-time audit. Read-only inputs, one process, resumable scratch.

Run with python scripts/iter10_missing.py --audit, inspect the
deterministic scratch plot sheets, then --report. No detector repair is applied.
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['TMPDIR'] = 'runs/tmp'
os.environ['MPLCONFIGDIR'] = 'runs/tmp/iter10_missing/mpl'
import argparse
import hashlib
import json
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, periodogram, find_peaks

REPO = Path(__file__).resolve().parents[1]
RUNS = Path('runs')
SCRATCH = RUNS / 'tmp/iter10_missing'
OUT = REPO / 'reports/benchmark/iter10'
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
from src.cardiac_index import online as O, stream as S
from src.data import tier_s, tier_s_access as A

KEYS = ['unit', 'channel', 'fold']
ROLES = ['rest', 'cond', 'calib_fit']
FEATS = ['pp0_ks', 'rg4_dist', 'pp0_ks_signed']
CAUSES = ['a', 'b', 'c', 'd', 'e', 'f']
VERSION = 'missing-v1'
# Frozen before any waveform quality calculation. These are engineering screens,
# not validated beat-error probabilities or physiological conclusions.
QUALITY = dict(segment_s=10, band_hz=[0.5, 8.0], peak_hz=[0.7, 3.0],
               peak_halfwidth_hz=0.15, present_fraction=0.95, max_gap_s=0.10,
               min_pulses=5, probable_power=0.60, probable_correlation=0.80,
               unusable_power=0.35, unusable_correlation=0.50)


def clean_json(v):
    if isinstance(v, dict): return {str(k): clean_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean_json(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
    return v


def finite_median(v):
    x = np.asarray(v, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def save_json(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(v), indent=2, allow_nan=False) + '\n')


def aligned(v):
    return v in {'same_hardware_clock', 'author_synchronised'} or str(v).startswith('offset_applied:')


class Wave:
    """Only selected channel arrays, legal clocks, masks, finite sample supports.

    A sample covers its nominal period, capped at the next sample. A genuine
    gap or masked sample is never filled. Segment boundaries remain explicit.
    """
    def __init__(self, root, metadata, channel):
        self.parts = []
        self.clockstats = []
        self.meta = metadata[metadata.channel_id.eq(channel)] if 'channel_id' in metadata else metadata.iloc[:0]
        for d in self.meta.to_dict('records'):
            if d['channel_state'] != 'present': continue
            d['release_processing'] = list(d['release_processing'])
            d['mask_codes_present'] = list(d['mask_codes_present'])
            r = tier_s.ChannelRecord(**d)
            stem = root / f'{channel}.{r.segment_id}'
            tp = Path(str(stem) + '.t.npy')
            timestamps = {(channel, r.segment_id): np.load(tp, mmap_mode='r', allow_pickle=False)} if tp.exists() else {}
            t = A.channel_time_axis(SimpleNamespace(channels=[r], timestamps=timestamps), channel, r.segment_id)
            x = np.load(str(stem) + '.npy', mmap_mode='r', allow_pickle=False)
            m = np.load(str(stem) + '.mask.npy', mmap_mode='r', allow_pickle=False)
            if x.ndim > 1: x = x[:, 0]
            if m.ndim > 1: m = m[:, 0]
            assert len(t) == len(x) == len(m)
            assert np.isfinite(t).all() and (np.diff(t) >= 0).all()
            positive = np.diff(t)
            positive = positive[positive > 0]
            # Native waveform rate defines sample support and filtering. The
            # positive timestamp median can be a packet-arrival spacing rather
            # than a sample period, especially for WAUC E4 exports.
            fs = A._channel_rate(r)
            if fs is None or not np.isfinite(fs) or fs <= 0:
                fs = 1 / np.median(positive) if len(positive) else np.nan
            assert np.isfinite(fs) and fs > 0
            self.clockstats.append(dict(channel=channel, segment=r.segment_id, samples=len(t),
                native_rate_hz=float(fs), median_positive_delta_s=float(np.median(positive)) if len(positive) else np.nan,
                duplicate_timestamp_fraction=float(np.mean(np.diff(t) == 0)) if len(t) > 1 else 0.,
                span_rate_hz=float(len(t) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else np.nan,
                gaps_over_two_native_samples=int((np.diff(t) > 2 / fs).sum()),
                unmasked_fraction=float(np.mean(m == 0)) if len(m) else 0.))
            good = (m == 0) & np.isfinite(x)
            end = t + 1 / fs
            if len(t) > 1: end[:-1] = np.minimum(end[:-1], t[1:])
            starts, ends = t[good], end[good]
            nonempty = ends > starts
            starts, ends = starts[nonempty], ends[nonempty]
            # Merge adjacent sample supports. This reduces long clean waveforms
            # to one interval and keeps masked/gap regions exact.
            if len(starts):
                br = np.r_[True, starts[1:] > ends[:-1] + 1e-8]
                ii = np.flatnonzero(br)
                jj = np.r_[ii[1:] - 1, len(ends) - 1]
                supports = np.column_stack([starts[ii], ends[jj]])
            else: supports = np.empty((0, 2))
            self.parts.append(dict(t=t, x=x, good=good, fs=float(fs), support=supports, segment=r.segment_id))
        supports = [p['support'] for p in self.parts if len(p['support'])]
        self.support = np.concatenate(supports) if supports else np.empty((0, 2))
        if len(self.support):
            self.support = self.support[np.argsort(self.support[:, 0], kind='stable')]
            merged = []
            for a, b in self.support:
                if merged and a <= merged[-1][1] + 1e-8: merged[-1][1] = max(b, merged[-1][1])
                else: merged.append([a, b])
            self.support = np.asarray(merged)
        self.csum = np.r_[0., np.cumsum(np.diff(self.support, axis=1).ravel())]

    def integral(self, t):
        t = np.asarray(t)
        if not len(self.support): return np.zeros_like(t, dtype=float)
        k = np.searchsorted(self.support[:, 0], t, side='right') - 1
        kk = np.maximum(k, 0)
        return np.where(k >= 0, self.csum[kk] + np.clip(t - self.support[kk, 0], 0, np.diff(self.support, axis=1).ravel()[kk]), 0)

    def fraction(self, a, b): return np.clip((self.integral(b) - self.integral(a)) / (np.asarray(b) - a), 0, 1)

    def present(self, t):
        t = np.asarray(t)
        if not len(self.support): return np.zeros(t.shape, bool)
        k = np.searchsorted(self.support[:, 0], t + 1e-8, side='right') - 1
        return (k >= 0) & (t < self.support[np.maximum(k, 0), 1])

    def segment(self, a, b):
        # Never combine release segments for morphology calculations.
        candidates = []
        for p in self.parts:
            i, j = np.searchsorted(p['t'], [a, b])
            if j > i:
                candidates.append((int(p['good'][i:j].sum()), p, i, j))
        if not candidates: return np.empty(0), np.empty(0), np.nan
        _, p, i, j = max(candidates, key=lambda q: q[0])
        return p['t'][i:j], np.where(p['good'][i:j], p['x'][i:j], np.nan), p['fs']


def raw_beats(c, rec, ch):
    p = REPO / 'data/derived/beats_v2' / c / rec / f'{ch}.parquet'
    if not p.exists(): return np.empty(0), np.empty(0, int), np.empty((0, 2))
    b = pd.read_parquet(p)
    r = pd.read_parquet(p.with_name(f'{ch}.runs.parquet'))
    return b.t.to_numpy(float), b.run_id.to_numpy(int), r[['t0', 't1']].to_numpy(float)


def contains(runs, t):
    t = np.asarray(t)
    if not len(runs): return np.zeros(t.shape, bool)
    k = np.searchsorted(runs[:, 0], t, side='right') - 1
    return (k >= 0) & (t <= runs[np.maximum(k, 0), 1])


def fresh(bt, grid):
    if not len(bt): return np.zeros(len(grid), bool)
    k = np.searchsorted(bt, grid, side='right') - 1
    return (k >= 0) & (grid - bt[np.maximum(k, 0)] <= 3.)


def beat_gates(b, grid):
    if b.empty:
        z = np.zeros(len(grid))
        return z, z, np.zeros(len(grid), bool), np.zeros(len(grid), bool), np.full(len(grid), -1)
    t, rr = b.t.to_numpy(float), b.rr.to_numpy(float)
    cv, _ = O.causal_valid(t, rr)
    cov = O.coverage(grid, t, rr, cv, 30.)
    allcov = O.coverage(grid, t, rr, np.ones(len(t), bool), 30.)
    br = np.r_[True, (t[1:] - rr[1:]) - t[:-1] > 5.] | (rr > 5.)
    run = np.cumsum(br) - 1
    first = np.flatnonzero(br)
    starts = np.where(rr[first] > 5., t[first], t[first] - rr[first])
    k = np.searchsorted(t, grid, side='right') - 1
    kk = np.maximum(k, 0)
    warm = (k >= 0) & (grid - starts[run[kk]] < 30.)
    recent = fresh(t, grid)
    return cov, allcov, recent, warm, np.where(k >= 0, run[kk], -1)


def quality(wave, a, detail=False):
    t, x, fs = wave.segment(a, a + 10.)
    r = dict(t0=float(a), present_fraction=float(wave.fraction(a, a + 10.)),
             dominant_hz=np.nan, spectral_share=np.nan, template_corr=np.nan,
             template_corr_p10=np.nan, pulse_correlations=[], n_pulses=0,
             quality='unusable', reason='insufficient_waveform', max_gap_s=10.)
    finite = np.isfinite(x)
    if not len(t) or finite.sum() < 5 or not np.isfinite(fs): return (r, None) if detail else r
    tv = t[finite]
    gap = float(np.max(np.diff(np.r_[a, tv, a + 10.])))
    r['max_gap_s'] = gap
    if r['present_fraction'] < .95 or gap > .10 + 1 / fs or finite.mean() < .95:
        return (r, (t, x, None, None, [])) if detail else r
    # At most 100-ms microgaps can enter this diagnostic, via local linear
    # interpolation. This never creates beat streams or valid index seconds.
    grid = np.arange(a, a + 10., 1 / fs)
    y = np.interp(grid, tv, x[finite])
    if np.std(y) <= max(1e-12, np.max(np.abs(y)) * 1e-12):
        r['reason'] = 'flat_waveform'
        return (r, (t, x, None, None, [])) if detail else r
    f, power = periodogram(y, fs=fs, detrend='linear', window='hann')
    band = (f >= .5) & (f <= min(8., fs / 2))
    peak = (f >= .7) & (f <= 3.)
    f0 = float(f[np.flatnonzero(peak)[np.argmax(power[peak])]])
    near = (np.abs(f - f0) <= .15) | (np.abs(f - 2 * f0) <= .15)
    share = float(power[band & near].sum() / power[band].sum()) if power[band].sum() > 0 else 0.
    filt = sosfiltfilt(butter(3, [.5, min(8., .45 * fs)], fs=fs, btype='bandpass', output='sos'), y)
    peaks, _ = find_peaks(filt, distance=max(1, int(.60 * fs / f0)), prominence=.20 * np.std(filt))
    pulses = []
    for i in range(1, len(peaks) - 1):
        lo = (peaks[i - 1] + peaks[i]) // 2
        hi = (peaks[i] + peaks[i + 1]) // 2
        if hi - lo < 5: continue
        pulse = np.interp(np.linspace(lo, hi, 64, endpoint=False), np.arange(lo, hi), filt[lo:hi])
        pulse -= pulse.mean()
        if np.std(pulse) > 0: pulses.append(pulse / np.std(pulse))
    corrs = []
    if len(pulses):
        template = np.median(pulses, axis=0)
        if np.std(template) > 0: corrs = [float(np.corrcoef(p, template)[0, 1]) for p in pulses]
    corr = float(np.median(corrs)) if corrs else np.nan
    r.update(dominant_hz=f0, spectral_share=share, template_corr=corr,
             template_corr_p10=float(np.percentile(corrs, 10)) if corrs else np.nan,
             pulse_correlations=corrs, n_pulses=len(corrs), reason='quality_thresholds')
    if len(corrs) >= 5 and share >= .60 and corr >= .80: r['quality'] = 'probably_recoverable'
    elif len(corrs) < 5 or share < .35 or not np.isfinite(corr) or corr < .50: r['quality'] = 'unusable'
    else: r['quality'] = 'ambiguous'
    return (r, (grid, y, f, power, pulses)) if detail else r


def agreement(ppg, ecg):
    """Median pulse delay and one-to-one +/-100-ms matching, without labels.

    Delay comes from raw pulse peaks minus their preceding R peak in the
    physiologically plausible operational interval [0.08, 0.50] seconds.
    The robust median removes a constant offset, never clock drift.
    """
    if not len(ecg) or not len(ppg): return np.nan, np.full(len(ppg), np.nan), np.full(len(ppg), -1), False
    k = np.searchsorted(ecg, ppg, side='right') - 1
    delta = ppg - ecg[np.maximum(k, 0)]
    good = (k >= 0) & (delta >= .08) & (delta <= .50)
    if good.sum() < 20: return np.nan, np.full(len(ppg), np.nan), np.full(len(ppg), -1), False
    delay = float(np.median(delta[good]))
    p = ppg - delay
    k = np.searchsorted(ecg, p)
    right = np.minimum(k, len(ecg) - 1)
    left = np.maximum(k - 1, 0)
    match = np.where(np.abs(ecg[left] - p) <= np.abs(ecg[right] - p), left, right)
    error = p - ecg[match]
    # Only one pulse can claim a reference R peak. Keep the nearest pulse.
    used = np.zeros(len(ppg), bool)
    best = {}
    for j in np.flatnonzero(np.abs(error) <= .10):
        ri = int(match[j])
        if ri not in best or abs(error[j]) < abs(error[best[ri]]): best[ri] = j
    used[list(best.values())] = True
    return delay, error, np.where(used, match, -1), True


def classify(missing, masks):
    out = np.full(len(missing), 'defined', dtype=object)
    pending = missing.copy()
    for cause, mask in zip(CAUSES, masks):
        take = pending & np.asarray(mask)
        out[take] = cause
        pending[take] = False
    assert not pending.any()
    return out


def summaries(d, mode):
    rows = []
    for (site, role, construct), g in d.groupby(['site', 'role', 'construct'], dropna=False, sort=True):
        n = len(g)
        counts = g.cause.value_counts()
        miss = n - int(counts.get('defined', 0))
        row = dict(mode=mode, corpus=g.corpus.iloc[0], site=site, role=role, construct=construct,
                   total=n, undefined=miss, undefined_pct=100 * miss / n,
                   **{c: int(counts.get(c, 0)) for c in CAUSES})
        row.update({c + '_pct': 100 * row[c] / n for c in CAUSES})
        if mode == 'window': row['stored'] = int(g.stored.sum())
        rows.append(row)
    return rows


def window_grid(c, b, spans, raw):
    """Reconstruct omitted paper3 rows with exact W30 span/step conventions."""
    rows = []
    stats = dict(stored_rows=0, reconstructed_rows=0, coverage_checked=0, n_beats_checked=0,
                 max_coverage_error=0., unmatched_stored=0)
    raw = raw[raw.modality.eq('ppg')].copy()
    # Actual I is finite iff all three centered components and donor scales
    # are finite. Compute with the official rest scaling once per corpus.
    import xeval as X
    import rest_scale as RS
    z = X.load_z('paper3', 30, c, first_channel=False, scale_mode='global')
    actual_i = RS.index(z, 'paper3', 30, c)
    zkey = ['unit', 'channel', 'fold', 'rec', 't0', 'role', 'construct', 'name']
    assert len(z) == len(pd.read_parquet(RUNS / 'benchmark/paper3/W30' / f'{c}.parquet'))
    ppgmask = z.modality.eq('ppg').to_numpy()
    raw['finite_i'] = np.isfinite(actual_i[ppgmask])
    raw['_rid'] = np.arange(len(raw))
    lookup = {}
    for r in raw.to_dict('records'):
        key = tuple(r[k] for k in zkey[:3]) + (r['rec'], round(r['t0'], 7), r['role'], r['construct'], r['name'])
        assert key not in lookup, ('duplicate stored window', c, key)
        lookup[key] = r
    seen = set()
    sg = {k: g for k, g in spans.groupby(KEYS, sort=False)}
    for key, bg in b.groupby(KEYS, sort=False):
        sp = sg[key]
        arrays = {}
        ref_windows = 0
        for rec, br in bg.groupby('rec', sort=False):
            br = br.sort_values('t')
            t, rr, v = br.t.to_numpy(), br.rr.to_numpy(), br.valid.to_numpy(bool)
            vv = S._vectors(np.where(v, rr, np.nan), br.seg.to_numpy(), 4)
            vs = np.full(len(t), -np.inf)
            if len(t) >= 4: vs[3:] = (t - rr)[:-3]
            arrays[rec] = (t, rr, v, np.isfinite(vv).all(1), vs)
        for r in sp[sp.role.eq('calib_fit')].itertuples():
            if r.rec not in arrays: continue
            t, rr, v, vec, vs = arrays[r.rec]
            for a in np.arange(r.t0, r.t1 - 30 + 1e-9, 7.5):
                sel = (t >= a) & (t < a + 30) & (t - rr >= a)
                if (sel & vec & (vs >= r.t0)).sum() >= 8: ref_windows += 1
        rrstored = raw[(raw.unit == key[0]) & (raw.channel == key[1]) & (raw.fold == key[2])]
        centers = rrstored[rrstored.role.eq('calib_fit')][FEATS].median()
        calmissing = ref_windows < 2 or not np.isfinite(centers).all()
        for r in sp[sp.role.isin(ROLES)].itertuples():
            data = arrays.get(r.rec, (np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0, bool), np.empty(0)))
            t, rr, v, vec, vs = data
            for a in np.arange(r.t0, r.t1 - 30 + 1e-9, 7.5 if r.role == 'calib_fit' else 15.):
                i, j = np.searchsorted(t, [a, a + 30.])
                idx = np.arange(i, j)
                idx = idx[t[idx] - rr[idx] >= a]
                cov = float(rr[idx][v[idx]].sum() / 30.)
                allcov = float(rr[idx].sum() / 30.)
                n = int(v[idx].sum())
                nv = int((vec[idx] & (vs[idx] >= r.t0 if r.role == 'calib_fit' else True)).sum())
                lk = key + (r.rec, round(a, 7), r.role, r.construct, r.name)
                stored = lookup.get(lk)
                if stored is not None:
                    err = abs(cov - stored['coverage'])
                    stats['max_coverage_error'] = max(stats['max_coverage_error'], err)
                    assert err < 1e-8 and n == stored['n_beats'], (c, err, n, stored['n_beats'])
                    seen.add(stored['_rid'])
                    finite = stored['finite_i']
                    stats['coverage_checked'] += 1
                    stats['n_beats_checked'] += 1
                else:
                    assert cov < .7 or not len(t), ('unexpected omitted adequate window', c, lk, cov)
                    finite = False
                rows.append(dict(corpus=c, unit=key[0], channel=key[1], fold=key[2], rec=r.rec,
                                 site=bg.site.iloc[0], role=r.role, construct=r.construct, name=r.name,
                                 t0=float(a), coverage=cov, all_coverage=allcov, n_beats=n, n_vectors=nv,
                                 stored=stored is not None, finite_i=finite, calibration_missing=calmissing))
    stats.update(stored_rows=len(raw), reconstructed_rows=len(rows), unmatched_stored=len(raw) - len(seen))
    assert stats['unmatched_stored'] == 0
    return pd.DataFrame(rows), stats


def make_plot(c, ch, rec, cause, bin0, wave, bt, ecg, q, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rr, detail = quality(wave, bin0, True)
    fig, ax = plt.subplots(2, 2, figsize=(10, 5.5))
    if detail is not None:
        t, x, f, power, pulses = detail
        ax[0, 0].plot(t - bin0, x, lw=.6)
        for beat in bt[(bt >= bin0) & (bt < bin0 + 10)]: ax[0, 0].axvline(beat - bin0, c='red', alpha=.4, lw=.7)
        for beat in ecg[(ecg >= bin0) & (ecg < bin0 + 10)]: ax[0, 0].axvline(beat - bin0, c='green', alpha=.4, lw=.7)
        if f is not None:
            ax[0, 1].plot(f, power / max(power.max(), 1e-20))
            ax[0, 1].set_xlim(.5, 8.)
            for ff in (q['dominant_hz'], 2 * q['dominant_hz']): ax[0, 1].axvspan(ff - .15, ff + .15, alpha=.2)
        for p in pulses: ax[1, 0].plot(np.linspace(0, 1, len(p)), p, alpha=.3, lw=.7)
        if pulses: ax[1, 0].plot(np.linspace(0, 1, 64), np.median(pulses, axis=0), c='black', lw=2.)
    ax[0, 0].set_title('Signal and stored PPG red / ECG green')
    ax[0, 1].set_title('Spectrum normalized to maximum')
    ax[1, 0].set_title('Independent diagnostic pulse templates')
    ax[1, 1].axis('off')
    ax[1, 1].text(0., .95, '\n'.join([f"cause {cause}, t={bin0:.0f}s", q['quality'],
        f"power share {q['spectral_share']:.3f}", f"peak {q['dominant_hz']:.2f} Hz",
        f"median correlation {q['template_corr']:.3f}", f"pulses {q['n_pulses']}",
        f"present fraction {q['present_fraction']:.3f}", f"record {hashlib.sha256(rec.encode()).hexdigest()[:10]}"]), va='top')
    fig.suptitle(f'{c} / {ch}')
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)


def audit_corpus(c):
    started = time.monotonic()
    cp = SCRATCH / c
    cp.mkdir(exist_ok=True)
    o = pd.read_parquet(RUNS / 'online/tau30' / f'{c}.parquet', filters=[('modality', '==', 'ppg')])
    b = pd.read_parquet(RUNS / 'stream_beats' / f'{c}.parquet', filters=[('modality', '==', 'ppg')])
    spans = pd.read_parquet(RUNS / 'stream_beats' / f'{c}__spans.parquet', filters=[('modality', '==', 'ppg')])
    raw = pd.read_parquet(RUNS / 'benchmark/paper3/W30' / f'{c}.parquet')
    wins, wcheck = window_grid(c, b, spans, raw)
    # Unit-level online reference and centering availability. A missing D
    # reference and a missing component center both belong to calibration.
    cal = {}
    sg = dict(list(spans.groupby(KEYS, sort=False)))
    for key, bg in b.groupby(KEYS, sort=False):
        pref = O.calib_pref(bg, sg[key], bg.center.iloc[0], bg.scale.iloc[0])
        og = o[(o.unit == key[0]) & (o.channel == key[1]) & (o.fold == key[2])]
        med = og[og.role.eq('calib_fit')][['K', 'D', 'S']].median()
        cal[key] = dict(missing=pref is None or not np.isfinite(med).all(), pref_missing=pref is None,
                        center_missing=not np.isfinite(med).all())
    o = o[o.role.isin(ROLES)].copy()
    second_parts, window_parts, qc_parts, episodes, pairrows, plots, checks, clocks = [], [], [], [], [], [], [], []
    for (rec, ch), rg in o.groupby(['rec', 'channel'], sort=True):
        root = REPO / 'data/processed' / c / 'signals' / rec
        mp = root / 'channels.parquet'
        meta = pd.read_parquet(mp) if mp.exists() else pd.DataFrame()
        wave = Wave(root, meta, ch)
        clocks += [dict(corpus=c, rec=rec, **clock) for clock in wave.clockstats]
        bt, bid, druns = raw_beats(c, rec, ch)
        rg = rg.copy()
        wg = wins[(wins.rec == rec) & (wins.channel == ch)].copy()
        for (unit, fold), g in rg.groupby(['unit', 'fold'], sort=False):
            br = b[(b.rec == rec) & (b.channel == ch) & (b.unit == unit) & (b.fold == fold)].sort_values('t')
            grid = g.t.to_numpy(float)
            cov, allcov, recent, warm, run = beat_gates(br, grid)
            err = float(np.max(np.abs(cov - g.coverage.to_numpy()))) if len(g) else 0.
            assert err < 1e-8 and np.array_equal(run, g.run.to_numpy())
            expected_valid = recent & ~warm & (cov >= .7)
            assert np.array_equal(expected_valid, g.valid.to_numpy(bool)), ('engine gate mismatch', c)
            idx = g.index
            rg.loc[idx, 'wave_present'] = wave.present(grid)
            rg.loc[idx, 'detector_present'] = fresh(bt, grid) & contains(druns, grid)
            rg.loc[idx, 'all_coverage'] = allcov
            rg.loc[idx, 'warm'] = warm
            rg.loc[idx, 'calibration_missing'] = cal[(unit, ch, fold)]['missing']
            checks.append(dict(rows=len(g), max_coverage_error=err, valid_matches=True, run_matches=True))
        missing = ~np.isfinite(rg.I.to_numpy())
        lowcov = rg.coverage.to_numpy() < .7
        # c means rejecting intervals is necessary for failure. If *all*
        # detected intervals cannot cover 70%, rejection alone cannot explain it.
        rg['cause'] = classify(missing, [~rg.wave_present.to_numpy(bool), ~rg.detector_present.to_numpy(bool),
            lowcov & (rg.all_coverage.to_numpy() >= .7), rg.warm.to_numpy(bool),
            rg.calibration_missing.to_numpy(bool), np.ones(len(rg), bool)])
        rg['detail'] = ''
        fm = rg.cause.eq('f')
        rg.loc[fm & (rg.coverage < .7), 'detail'] = 'sparse_intervals_without_sufficient_rejection_counterfactual'
        rg.loc[fm & (rg.coverage >= .7) & ~rg.valid, 'detail'] = 'stale_closed_interval_despite_recent_detected_peak'
        rg.loc[fm & rg.valid & rg.D.isna(), 'detail'] = 'D_undefined_after_gates_likely_fewer_than_6_effective_vectors'
        rg.loc[fm & rg.detail.eq(''), 'detail'] = 'component_or_population_scaling_undefined'
        if len(wg):
            wf = wave.fraction(wg.t0.to_numpy(), wg.t0.to_numpy() + 30.)
            wg['wave_fraction'] = wf
            # Whole-window analogues of point staleness and run coverage.
            dr = np.zeros(len(wg))
            for a, e in druns:
                dr += np.maximum(0, np.minimum(wg.t0.to_numpy() + 30, e) - np.maximum(wg.t0.to_numpy(), a)) / 30
            wg['detector_fraction'] = np.minimum(dr, 1)
            wg['cause'] = classify(~wg.finite_i.to_numpy(bool), [wf < .7,
                (wg.all_coverage.to_numpy() < .7) | (dr < .7),
                (wg.coverage.to_numpy() < .7) & (wg.all_coverage.to_numpy() >= .7),
                np.zeros(len(wg), bool), wg.calibration_missing.to_numpy(bool), np.ones(len(wg), bool)])
            wg['detail'] = np.where(wg.cause.eq('f') & (wg.n_vectors < 8), 'fewer_than_8_vectors',
                                    np.where(wg.cause.eq('f'), 'point_process_count_or_other_component', ''))
            window_parts.append(wg)
        # Quality cache covers every b/c episode and context in the trailing
        # 30 seconds. The ten-second recording-clock bins are shared across folds.
        eligible = rg.cause.isin(['b', 'c'])
        binlist = sorted(set(np.floor(rg.loc[eligible, 't'] / 10).astype(int)))
        context_bins = sorted({j - d for j in binlist for d in range(4)})
        qdict = {j: quality(wave, j * 10.) for j in context_bins}
        for j, q in qdict.items(): qc_parts.append(dict(corpus=c, rec=rec, channel=ch, **q))
        rg['quality'] = [qdict.get(int(np.floor(t / 10)), {}).get('quality', 'not_audited') for t in rg.t]
        # A strict opportunity screen needs probable signal throughout the
        # preceding 30 s, existing calibration and an already mature run.
        rg['strict_opportunity'] = [bool(cause in ['b', 'c'] and not warm and not cm and
            all(qdict.get(j - d, {}).get('quality') == 'probably_recoverable' for d in range(4)))
            for cause, warm, cm, j in zip(rg.cause, rg.warm, rg.calibration_missing, np.floor(rg.t / 10).astype(int))]
        # Episodes are distinct role/construct/cause stretches in each fold.
        for key, g in rg[eligible].groupby(['unit', 'fold', 'role', 'construct', 'cause'], sort=True):
            g = g.sort_values('t')
            br = np.r_[True, np.diff(g.t) > 1.]
            for _, ep in g.groupby(np.cumsum(br)):
                bins = sorted(set(np.floor(ep.t / 10).astype(int)))
                episodes.append(dict(corpus=c, rec=rec, channel=ch, unit=key[0], fold=key[1], role=key[2],
                    construct=key[3], cause=key[4], t0=int(ep.t.iloc[0]), t1=int(ep.t.iloc[-1]) + 1,
                    seconds=len(ep), segments=[dict(t0=j * 10, quality=qdict[j]['quality'],
                        spectral_share=qdict[j]['spectral_share'], dominant_hz=qdict[j]['dominant_hz'],
                        template_corr=qdict[j]['template_corr']) for j in bins]))
        # ECG selected deterministically from the stored beat manifest, only
        # when both channel metadata explicitly permit cross-device pairing.
        man = pd.read_parquet(REPO / 'data/derived/beats_v2' / c / '_manifest.parquet')
        candidates = man[(man.rec == rec) & man.modality.eq('ecg') & man.status.eq('ok')].sort_values('ch')
        ecg, ecgid, ech, pair_status = np.empty(0), np.empty(0, int), None, 'no_simultaneous_stored_ECG'
        pa = not wave.meta.empty and wave.meta.alignment_status.map(aligned).all()
        for candidate in candidates.ch:
            em = meta[meta.channel_id.eq(candidate)]
            if pa and not em.empty and em.alignment_status.map(aligned).all():
                ecg, ecgid, _ = raw_beats(c, rec, candidate)
                if len(ecg): ech, pair_status = candidate, 'aligned_metadata'; break
            else: pair_status = 'excluded_unaligned_metadata'
        delay, error, matched, delayok = agreement(bt, ecg)
        rg['ecg_recent'] = fresh(ecg, rg.t.to_numpy()) if ech else False
        if ech and len(ecg) >= 2:
            same = np.diff(ecgid) == 0
            et, err = ecg[1:][same], np.diff(ecg)[same]
            ev, _ = O.causal_valid(et, err)
            rg['ecg_clean_coverage'] = O.coverage(rg.t.to_numpy(), et, err, ev, 30.)
        else: rg['ecg_clean_coverage'] = np.nan
        # Physical paired seconds are deduplicated across calibration folds.
        physical = rg.drop_duplicates(['t', 'role', 'construct', 'cause'])
        for (role, construct, cause), g in physical.groupby(['role', 'construct', 'cause'], sort=True):
            seconds = set(g.t.astype(int))
            ps = np.array([int(np.ceil(x)) in seconds for x in bt], bool)
            es = np.array([int(np.ceil(x + delay)) in seconds for x in ecg], bool) if delayok else np.zeros(len(ecg), bool)
            good = ps & (matched >= 0)
            eeg = ecg[es]
            rrerr = []
            if delayok:
                for i in np.flatnonzero(good)[1:]:
                    if i and good[i - 1] and bid[i] == bid[i - 1] and matched[i] == matched[i - 1] + 1:
                        rrerr.append(abs((bt[i] - bt[i - 1]) - (ecg[matched[i]] - ecg[matched[i - 1]])))
            pairrows.append(dict(corpus=c, channel=ch, site=rg.site.iloc[0], rec=rec, ecg_channel=ech,
                pair_status=pair_status, role=role, construct=construct, cause=cause, seconds=len(g),
                ecg_recent_seconds=int(g.ecg_recent.sum()),
                ecg_good_coverage_seconds=int((g.ecg_clean_coverage >= .7).sum()),
                ppg_beats=int(ps.sum()), ecg_beats=len(eeg), matched_ppg=int(good.sum()),
                delay_s=delay, delay_identifiable=delayok,
                median_abs_timing_error_s=float(np.median(np.abs(error[good]))) if good.any() else np.nan,
                median_abs_interval_error_s=float(np.median(rrerr)) if rrerr else np.nan,
                interval_pairs=len(rrerr)))
        # Two deterministic examples per available cause, from the two quality
        # extremes when present. Hash selection prevents choosing nice examples.
        for cause in ['b', 'c']:
            bins = set(np.floor(rg.loc[rg.cause.eq(cause), 't'] / 10).astype(int))
            if not bins: continue
            for qclass in ['probably_recoverable', 'unusable', 'ambiguous']:
                choices = [j for j in bins if qdict[j]['quality'] == qclass]
                if not choices: continue
                j = min(choices, key=lambda jj: hashlib.sha256(f'{c}|{rec}|{ch}|{cause}|{jj}'.encode()).hexdigest())
                # Save candidate description now. Actual per-corpus sampling
                # across records is done below, still deterministic.
                plots.append(dict(corpus=c, rec=rec, channel=ch, cause=cause, t0=j * 10,
                                  quality=qclass, ecg_channel=ech,
                                  rank=hashlib.sha256(f'{c}|{rec}|{ch}|{cause}|{j}'.encode()).hexdigest()))
        keep = ['corpus', 'unit', 'channel', 'site', 'fold', 'rec', 't', 'role', 'construct', 'cause', 'detail',
                'coverage', 'all_coverage', 'wave_present', 'detector_present', 'warm', 'calibration_missing',
                'quality', 'strict_opportunity', 'ecg_recent', 'ecg_clean_coverage']
        second_parts.append(rg[keep])
    seconds = pd.concat(second_parts, ignore_index=True)
    windows = pd.concat(window_parts, ignore_index=True)
    assert len(seconds) == len(o) and len(windows) == len(wins)
    seconds.to_parquet(cp / 'seconds.parquet', index=False)
    windows.to_parquet(cp / 'windows.parquet', index=False)
    pd.DataFrame(qc_parts).to_parquet(cp / 'quality.parquet', index=False)
    save_json(cp / 'episodes.json', episodes)
    plot_chosen = []
    for cause in ['b', 'c']:
        pool = [p for p in plots if p['cause'] == cause]
        selected = []
        for qclass in ['probably_recoverable', 'unusable', 'ambiguous']:
            choices = [p for p in pool if p['quality'] == qclass]
            if choices: selected.append(min(choices, key=lambda p: p['rank']))
            if len(selected) >= 2: break
        for i, p in enumerate(selected):
            root = REPO / 'data/processed' / c / 'signals' / p['rec']
            wave = Wave(root, pd.read_parquet(root / 'channels.parquet'), p['channel'])
            bt, _, _ = raw_beats(c, p['rec'], p['channel'])
            ecg = raw_beats(c, p['rec'], p['ecg_channel'])[0] if p['ecg_channel'] else np.empty(0)
            target = cp / f'plot_{cause}_{i}.png'
            q = quality(wave, p['t0'])
            make_plot(c, p['channel'], p['rec'], cause, p['t0'], wave, bt, ecg, q, target)
            plot_chosen.append(p | dict(path=str(target)))
    man = pd.read_parquet(REPO / 'data/derived/beats_v2' / c / '_manifest.parquet')
    man = man[man.modality.eq('ppg')]
    result = dict(corpus=c, version=VERSION, continuous=summaries(seconds, 'continuous'),
                  window=summaries(windows, 'window'), window_checks=wcheck,
                  continuous_checks=dict(rows=sum(x['rows'] for x in checks),
                     max_coverage_error=max(x['max_coverage_error'] for x in checks), valid_matches=True, run_matches=True),
                  reference_units=list(cal.values()), pair_recordings=pairrows, plots=plot_chosen,
                  waveform_clocks=clocks,
                  inventory=dict(manifest_recording_channels=len(man), represented_recording_channels=len(o[['rec','channel']].drop_duplicates()),
                     manifest_statuses=man.status.value_counts().to_dict()),
                  residual_details=seconds[seconds.cause.eq('f')].detail.value_counts().to_dict(),
                  elapsed_s=time.monotonic() - started)
    save_json(cp / 'result.json', result)
    print(f'{c}: {len(seconds):,} labelled seconds, {len(windows):,} windows, {len(episodes):,} episodes, {result["elapsed_s"]:.1f}s', flush=True)
    return result


def discover():
    corpora = []
    for p in sorted((RUNS / 'online/tau30').glob('*.parquet')):
        d = pd.read_parquet(p, columns=['modality', 'channel'])
        if d.modality.eq('ppg').any(): corpora.append(p.stem)
    return corpora


def synthetic_checks():
    # Coverage and precedence checks intentionally exercise failure mechanisms.
    wave = Wave.__new__(Wave)
    wave.support = np.array([[0., 1.], [2., 4.]])
    wave.csum = np.array([0., 1., 3.])
    assert np.allclose(wave.fraction(np.array([0., 1., 3.]), np.array([4., 2., 5.])), [.75, 0., .5])
    assert np.array_equal(wave.present([.5, 1.5, 2., 4.]), [True, False, True, False])
    assert classify(np.ones(6, bool), [np.arange(6) >= k for k in range(6)]).tolist() == ['a'] * 6
    assert classify(np.ones(6, bool), [np.arange(6) == k for k in range(6)]).tolist() == CAUSES
    t = np.arange(0, 60, 1 / 64)
    x = np.sin(2 * np.pi * 1.2 * t) + .2 * np.sin(2 * np.pi * 2.4 * t)
    fake = SimpleNamespace(segment=lambda a,b: (t[(t>=a)&(t<b)],x[(t>=a)&(t<b)],64.), fraction=lambda a,b:1.)
    q = quality(fake, 10.)
    assert q['quality'] == 'probably_recoverable' and abs(q['dominant_hz'] - 1.2) < .01
    rng = np.random.default_rng(100010)
    y = rng.normal(size=len(t))
    noise = SimpleNamespace(segment=lambda a,b: (t[(t>=a)&(t<b)],y[(t>=a)&(t<b)],64.), fraction=lambda a,b:1.)
    assert quality(noise, 10.)['quality'] == 'unusable'
    et = np.arange(0, 100, .8)
    pt = et + .22
    delay, err, match, ok = agreement(pt, et)
    assert ok and abs(delay - .22) < 1e-8 and (match >= 0).all() and np.max(np.abs(err)) < 1e-8
    double = np.sort(np.r_[pt, pt + .02])
    _, _, match, _ = agreement(double, et)
    assert (match >= 0).sum() == len(et)
    save_json(SCRATCH / 'validation.json', dict(coverage=True, precedence=True, periodic_waveform=q,
               noise_rejected=True, pulse_delay=True, one_to_one_matching=True))


def sheets(results):
    from PIL import Image, ImageOps, ImageDraw
    pages = []
    for start in range(0, len(results), 4):
        sheet = Image.new('RGB', (2400, 1480), 'white')
        for row, result in enumerate(results[start:start + 4]):
            for col, p in enumerate(result['plots']):
                im = Image.open(p['path']).convert('RGB')
                im.thumbnail((600, 365))
                sheet.paste(im, (600 * col, 370 * row))
        target = SCRATCH / f'plot_sheet_{start // 4 + 1}.png'
        sheet.save(target)
        pages.append(str(target))
    save_json(SCRATCH / 'plot_manifest.json', dict(sheets=pages, plots=[p for r in results for p in r['plots']]))
    return pages


def mdtable(rows, cols):
    if not rows: return 'No eligible observations.'
    def fmt(x):
        if x is None: return '—'
        if isinstance(x, (float, np.floating)): return f'{x:.2f}' if np.isfinite(x) else '—'
        return str(x).replace('|', '/')
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |'] +
                     ['| ' + ' | '.join(fmt(r.get(k)) for k in cols) + ' |' for r in rows])


def paired_diagnostics(c, seconds, result):
    """Quality-stratified one-to-one agreement on deduplicated exposure.

    Recall counts only ECG peaks in the same shifted exposure, preventing
    boundary matches from increasing recall beyond 100 percent.
    """
    rows = []
    pairing = {(p['rec'], p['channel']): p for p in result['pair_recordings']}
    for (rec, ch), g in seconds.groupby(['rec', 'channel'], sort=True):
        identity = pairing[(rec, ch)]
        ech = identity['ecg_channel']
        bt, bid, _ = raw_beats(c, rec, ch)
        ecg, eid, _ = raw_beats(c, rec, ech) if ech else (np.empty(0), np.empty(0, int), None)
        delay, error, matched, ok = agreement(bt, ecg)
        physical = g.drop_duplicates(['t', 'role', 'construct', 'cause'])
        split = []
        for (role, construct, cause), group in physical.groupby(['role', 'construct', 'cause'], sort=True):
            split.append((role, construct, cause, 'all', group))
            if cause in ['b', 'c']:
                for qclass, qg in group.groupby('quality', sort=True): split.append((role, construct, cause, qclass, qg))
        for role, construct, cause, qclass, group in split:
            ts = group.t.to_numpy(int)
            ps = np.isin(np.ceil(bt).astype(int), ts)
            es = np.isin(np.ceil(ecg + delay).astype(int), ts) if ok else np.zeros(len(ecg), bool)
            good = ps & (matched >= 0)
            matched_ecg = np.unique(matched[good])
            recall_matches = int(es[matched_ecg].sum()) if len(matched_ecg) else 0
            rrerrors = []
            for i in np.flatnonzero(good):
                if i and good[i - 1] and bid[i] == bid[i - 1] and matched[i] == matched[i - 1] + 1 and eid[matched[i]] == eid[matched[i - 1]]:
                    rrerrors.append(abs((bt[i] - bt[i - 1]) - (ecg[matched[i]] - ecg[matched[i - 1]])))
            rows.append(dict(corpus=c, rec=rec, channel=ch, ecg_channel=ech, site=g.site.iloc[0],
                pair_status=identity['pair_status'], role=role, construct=construct, cause=cause, quality=qclass,
                seconds=len(group), aligned_seconds=len(group) if ech else 0,
                ecg_recent_seconds=int(group.ecg_recent.sum()) if ech else 0,
                ecg_good_coverage_seconds=int((group.ecg_clean_coverage >= .7).sum()) if ech else 0,
                ppg_beats=int(ps.sum()) if ech and ok else 0, ecg_beats=int(es.sum()),
                matched_ppg=int(good.sum()), matched_ecg=recall_matches,
                delay_s=delay, delay_identifiable=ok,
                median_abs_timing_error_s=float(np.median(np.abs(error[good]))) if good.any() else np.nan,
                median_abs_interval_error_s=float(np.median(rrerrors)) if rrerrors else np.nan,
                interval_pairs=len(rrerrors)))
    save_json(SCRATCH / c / 'paired_diagnostics.json', rows)
    result['pair_recordings'] = rows
    aggregated = []
    p = pd.DataFrame(rows)
    for (channel, site, role, cause, qclass), g in p.groupby(['channel', 'site', 'role', 'cause', 'quality']):
        a = g[g.ecg_channel.notna()]
        n = int(a.aligned_seconds.sum())
        aggregated.append(dict(corpus=c, channel=channel, site=site, role=role, cause=cause, quality=qclass,
            seconds=int(g.seconds.sum()), aligned_seconds=n, agreement_seconds=int(a.loc[a.delay_identifiable, 'seconds'].sum()),
            ecg_recent_pct=100 * a.ecg_recent_seconds.sum() / n if n else np.nan,
            ecg_coverage70_pct=100 * a.ecg_good_coverage_seconds.sum() / n if n else np.nan,
            ppg_beats=int(a.ppg_beats.sum()), ecg_beats=int(a.ecg_beats.sum()), matched=int(a.matched_ppg.sum()),
            matched_ecg=int(a.matched_ecg.sum()),
            precision_pct=100 * a.matched_ppg.sum() / a.ppg_beats.sum() if a.ppg_beats.sum() else np.nan,
            recall_pct=100 * a.matched_ecg.sum() / a.ecg_beats.sum() if a.ecg_beats.sum() else np.nan,
            median_record_delay_ms=1000 * finite_median(a.delay_s) if n else np.nan,
            median_record_abs_error_ms=1000 * finite_median(a.median_abs_timing_error_s) if n else np.nan,
            median_record_interval_error_ms=1000 * finite_median(a.median_abs_interval_error_s) if n else np.nan))
    assert all(0 <= a[k] <= 100 + 1e-8 for a in aggregated for k in ['precision_pct', 'recall_pct'] if np.isfinite(a[k]))
    return aggregated


def verify_residual_vectors(c, seconds):
    """Recompute effective vector count for every residual D failure."""
    sel = seconds.cause.eq('f') & seconds.detail.str.startswith('D_undefined')
    if not sel.any(): return []
    keycols = ['unit','channel','fold','rec','t']
    stored = pd.read_parquet(RUNS / 'online/tau30' / f'{c}.parquet', columns=keycols + ['valid'])
    lookup = stored.set_index(keycols).valid
    valid = lookup.reindex(pd.MultiIndex.from_frame(seconds.loc[sel,keycols])).to_numpy(bool)
    stale_indices = seconds.index[sel][~valid]
    seconds.loc[stale_indices, 'detail'] = 'stale_closed_interval_despite_recent_detected_peak'
    sel = seconds.cause.eq('f') & seconds.detail.str.startswith('D_undefined')
    if not sel.any():
        save_json(SCRATCH / c / 'residual_vector_checks.json', [])
        return []
    beats = pd.read_parquet(RUNS / 'stream_beats' / f'{c}.parquet', filters=[('modality','==','ppg')])
    rows = []
    for (unit, ch, fold, rec), g in seconds[sel].groupby(['unit','channel','fold','rec']):
        b = beats[(beats.unit == unit) & (beats.channel == ch) & (beats.fold == fold) & (beats.rec == rec)].sort_values('t')
        t, rr = b.t.to_numpy(float), b.rr.to_numpy(float)
        cv, stretch = O.causal_valid(t, rr)
        br = np.r_[True, (t[1:] - rr[1:]) - t[:-1] > 5.] | (rr > 5.)
        first = np.flatnonzero(br)
        neff = np.full(len(t), np.nan)
        for j, a in enumerate(first):
            e = first[j + 1] if j + 1 < len(first) else len(t)
            X = S._vectors(np.where(cv[a:e], rr[a:e], np.nan), stretch[a:e], 4)
            weights = np.isfinite(X).all(1).astype(float)
            dlog = -np.r_[0., np.diff(t[a:e])] / 30.
            _, neff[a:e] = O._ew_mean(np.zeros(e-a), weights, dlog)
        k = np.searchsorted(t, g.t.to_numpy(), side='right') - 1
        assert (k >= 0).all()
        values = neff[k]
        assert ((values < 6.) | ~np.isfinite(values)).all(), ('unexplained D residual',c,unit,rec)
        seconds.loc[g.index, 'detail'] = 'D_undefined_fewer_than_6_effective_vectors_verified'
        rows += [dict(corpus=c, unit=unit, channel=ch, fold=fold, rec=rec, t=float(ti), vector_neff=float(nv))
                 for ti,nv in zip(g.t, values)]
    save_json(SCRATCH / c / 'residual_vector_checks.json', rows)
    return rows


def report(results):
    continuous = [x for r in results for x in r['continuous']]
    windows = [x for r in results for x in r['window']]
    recover, gains, pairs, primary, clock_summary = [], [], [], [], []
    import xeval as X
    for r in results:
        c = r['corpus']
        d = pd.read_parquet(SCRATCH / c / 'seconds.parquet')
        r['residual_vector_checks'] = verify_residual_vectors(c, d)
        r['residual_details'] = d[d.cause.eq('f')].detail.value_counts().to_dict()
        d.to_parquet(SCRATCH / c / 'seconds.parquet', index=False)
        assert d.cause.isin(['defined'] + CAUSES).all()
        assert d.loc[d.cause.isin(['b','c']), 'quality'].isin(['probably_recoverable','ambiguous','unusable']).all()
        for mode in ['continuous','window']:
            assert all(sum(row[cause] for cause in CAUSES) == row['undefined'] for row in r[mode])
        assert r['continuous_checks']['valid_matches'] and r['continuous_checks']['run_matches']
        assert r['continuous_checks']['max_coverage_error'] < 1e-8
        assert r['window_checks']['unmatched_stored'] == 0
        assert r['window_checks']['max_coverage_error'] < 1e-8
        clocks = pd.DataFrame(r['waveform_clocks'])
        implied = 1 / clocks.median_positive_delta_s
        clock_summary.append(dict(corpus=c, segments=len(clocks),
            median_native_hz=finite_median(clocks.native_rate_hz), median_positive_delta_rate_hz=finite_median(implied),
            median_duplicate_pct=100 * finite_median(clocks.duplicate_timestamp_fraction),
            segments_rate_mismatch=int((np.abs(implied / clocks.native_rate_hz - 1) > .02).sum()),
            median_unmasked_pct=100 * finite_median(clocks.unmasked_fraction)))
        for (site, role, cause), g in d[d.cause.isin(['b','c'])].groupby(['site','role','cause']):
            n = len(g)
            counts = g.quality.value_counts()
            recover.append(dict(corpus=c, site=site, role=role, cause=cause, seconds=n,
                **{q: int(counts.get(q, 0)) for q in ['probably_recoverable','ambiguous','unusable']},
                probable_pct=100 * counts.get('probably_recoverable', 0) / n))
        for (site, construct), g in d[d.role.eq('cond')].groupby(['site', 'construct']):
            bc = g.cause.isin(['b','c'])
            probable = bc & g.quality.eq('probably_recoverable')
            strict = g.strict_opportunity.to_numpy(bool)
            n = len(g)
            gains.append(dict(corpus=c, site=site, construct=construct, task_seconds=n, missing_seconds=int(g.cause.ne('defined').sum()),
                probable_seconds=int(probable.sum()), strict_seconds=int(strict.sum()),
                probable_cap_pp=100 * probable.sum() / n, strict_cap_pp=100 * strict.sum() / n,
                expected_gain_unvalidated_pp=None, conditional_50pct_yield_pp=50 * strict.sum() / n))
        pairs += paired_diagnostics(c, d, r)
        cfg = X.CONDS.get(c, {})
        if cfg.get('primary'):
            con = cfg['primary'][0]
            full = pd.read_parquet(RUNS / 'online/tau30' / f'{c}.parquet', columns=['channel', 'modality'])
            first = full.channel.iloc[0]
            if full.modality.iloc[0] == 'ppg':
                selected = d[(d.channel == first) & d.role.eq('cond') & d.construct.eq(con)].copy()
                for cause in CAUSES: selected[cause] = selected.cause.eq(cause).astype(float)
                selected['undefined'] = selected.cause.ne('defined').astype(float)
                av = selected.groupby(['unit','fold'])[CAUSES + ['undefined']].mean().groupby(level=0).mean()
                primary.append(dict(corpus=c, site=selected.site.iloc[0], construct=con, units=len(av),
                    undefined_pct=100 * av.undefined.mean(), **{cause+'_pct':100 * av[cause].mean() for cause in CAUSES}))
    reviewed = SCRATCH / 'plot_review.json'
    assert reviewed.exists(), 'Inspect plot sheets and write scratch/plot_review.json before finalizing'
    review = json.loads(reviewed.read_text())
    allplots = [p for r in results for p in r['plots']]
    assert set(review['reviewed_paths']) == {p['path'] for p in allplots}
    assert all(review['plot_sha256'][p['path']] == hashlib.sha256(Path(p['path']).read_bytes()).hexdigest() for p in allplots)
    total = sum(x['total'] for x in continuous)
    missing = sum(x['undefined'] for x in continuous)
    payload = dict(version=VERSION, quality_thresholds=QUALITY, continuous=continuous, window=windows,
                   recoverability=recover, repair_opportunities=gains, ECG=pairs, primary_unit_weighted=primary,
                   waveform_clock_summary=clock_summary, corpora=results,
                   visual_review=review, total_labelled_seconds=total, total_missing_seconds=missing,
                   estimand='stored unit/channel/fold seconds and reconstructed unit/channel/fold windows',
                   repair='One quality-qualified alternate PPG detector to be tested. No pipeline implementation.',
                   expected_gain='Unidentified before repair validation. Strict opportunity and 50% conditional yield are supplied.')
    save_json(OUT / 'missing.json', payload)
    cols = ['corpus','site','construct','total','undefined_pct'] + [c + '_pct' for c in CAUSES]
    causes_total = {cause:sum(r[cause] for r in continuous) for cause in CAUSES}
    def pair_value(c, ch, cause, quality, field, decimals=1):
        row = next((p for p in pairs if p['corpus'] == c and p['channel'] == ch and p['role'] == 'cond'
                    and p['cause'] == cause and p['quality'] == quality), {})
        v = row.get(field, np.nan)
        return f'{v:.{decimals}f}' if np.isfinite(v) else 'undefined'
    focus = [('VitaStress','stress'),('Stress-Predict','stress'),('AffectiveROAD','stress'),('WDDFIS','stress'),('UNIVERSE','load')]
    focus_rows = [next(g for g in gains if g['corpus'] == c and g['site'] == 'wrist' and g['construct'] == con) for c, con in focus]
    wrist_load = next(g for g in gains if g['corpus'] == 'MAUS' and g['site'] == 'wrist' and g['construct'] == 'load')
    opportunity_text = ('For the five high-missingness wrist datasets highlighted in the brief, local probable-quality stress/load opportunities are '
        + ', '.join(f"{g['corpus']} {g['probable_cap_pp']:.2f}" for g in focus_rows)
        + ' percentage points of task time. Their strict opportunities in that order are '
        + ', '.join(f"{g['strict_cap_pp']:.2f}" for g in focus_rows)
        + ' percentage points. The 50% strict-yield planning expectations are '
        + ', '.join(f"{g['conditional_50pct_yield_pp']:.2f}" for g in focus_rows)
        + ' percentage points. None establishes the proposed ten-point coverage gain. MAUS wrist has a strict load opportunity of '
        + f"{wrist_load['strict_cap_pp']:.2f} percentage points, with a {wrist_load['conditional_50pct_yield_pp']:.2f}-point 50% yield scenario, "
        + 'but it lacks verified wrist-to-ECG alignment. This supports a bounded detector validation trial, not an expectation of a large general wrist recovery. '
        + 'The ceilings concern directly attributed b/c seconds. A successful detector could also rescue later coverage deficits, warm-up or calibration, which these local ceilings do not count.')
    pairtext = ('The ECG availability check is stronger than the beat-agreement check. Among probable-quality task cleaning episodes, trailing ECG coverage reaches '
        + ', '.join(f"{pair_value(c, ch, 'c', 'probably_recoverable', 'ecg_coverage70_pct')}% in {c}" for c,ch in
                    [('WESAD','wrist_bvp'),('VerBIO','e4_bvp'),('PPG-DaLiA','wrist_bvp')])
        + '. Yet original PPG precision/recall under the fixed median-delay match are '
        + ', '.join(f"{pair_value(c, ch, 'c', 'probably_recoverable', 'precision_pct')}%/{pair_value(c, ch, 'c', 'probably_recoverable', 'recall_pct')}% in {c}" for c,ch in
                    [('WESAD','wrist_bvp'),('VerBIO','e4_bvp'),('PPG-DaLiA','wrist_bvp')])
        + '. Defined task PPG seconds also have low corresponding agreement, '
        + ', '.join(f"{pair_value(c, ch, 'defined', 'all', 'precision_pct')}%/{pair_value(c, ch, 'defined', 'all', 'recall_pct')}% in {c}" for c,ch in
                    [('WESAD','wrist_bvp'),('PPG-DaLiA','wrist_bvp')])
        + '. These low values prevent treating metadata synchronization plus a constant delay as verified wrist beat ground truth. '
        + 'Pulse timing, detection error, residual clock error and delay variation are unresolved contributors. Paired ECG covers the lost time, but this audit does not isolate those contributors. '
        + f"MAUS finger PPG is a useful positive control, with {pair_value('MAUS', 'inf_ppg', 'defined', 'all', 'precision_pct', 2)}% precision "
        + f"and {pair_value('MAUS', 'inf_ppg', 'defined', 'all', 'recall_pct', 2)}% recall on defined task seconds. "
        + f"The corresponding ADABASE finger values are {pair_value('ADABASE', 'ppg', 'defined', 'all', 'precision_pct')}% and "
        + f"{pair_value('ADABASE', 'ppg', 'defined', 'all', 'recall_pct')}%.")
    lead = (f"Necessary interval-rejection failures account for {100 * causes_total['c'] / missing:.1f}% of undefined labelled observations. "
            f"Waveform absence accounts for {100 * causes_total['a'] / missing:.1f}%. "
            'Recorded waveform often remains available, but fixed spectral/template screens alone do not establish that accurate beats can be recovered. ')
    lines = ['# Where PPG time is lost and whether the signal can recover it', '', lead, '',
        f'The audit covers all {len(results)} corpora with a PPG/BVP channel in the stored τ30 continuous outputs. '
        f'It attributes all {missing:,} undefined observations among {total:,} labelled unit/channel/fold seconds. '
        'Rest, task and calibration are separate. Missingness is a measurement and processing outcome and carries no physiological interpretation.', '',
        '## Attribution and denominators', '',
        'Each undefined second receives the first applicable cause: (a) no finite unmasked waveform sample support at that time, '
        '(b) no stored detected pulse in the preceding 3 s or time outside the detector run, '
        '(c) cleaned coverage below 70% although coverage using every detected interval would reach 70%, '
        '(d) less than 30 s since an engine run began, (e) absent personal geometry reference or absent calibration component median, '
        '(f) remaining engine condition. Cause c uses a necessary-rejection counterfactual. Sparse detected intervals that cannot reach 70% even before cleaning fall into f when b and d do not apply.', '',
        'Sample support is a nominal sample period capped at the next timestamp. Masks and clock gaps are preserved. '
        'The Tier S access layer enforces legal clocks. Morphology computations never combine release segments. '
        'Continuous coverage, run IDs and the validity gate were independently reconstructed and match every labelled row. '
        'The existing 20 s display smoothing preserves NaNs. Defined seconds stay defined in this audit, even if a diagnostic source-support gate would veto them.', '',
        'All percentages in the attribution tables use the total labelled seconds or intended windows in that row, so a–f sum to undefined_pct. '
        'The JSON also contains exact cause counts. Channel sides are pooled within site. Calibration folds and channels represent repeated exposure to the same recorded time, not independent seconds. '
        'No headline corpus averaging or primary-task restriction is imposed. Every labelled cond construct is included, including physical activity, emotion and recovery.', '',
        'The window audit reconstructs W30 windows with 15 s evaluation steps and 7.5 s calibration steps from stream spans. '
        'The saved paper3 files omit coverage failures and records without interval streams. Those intended windows are included here. '
        'Every saved PPG row matches the reconstructed key, coverage and n_beats. The official rest_scale index is computed for saved rows, including its calibration centering and family-excluded donor scales. '
        'For windows, a means less than 70% raw waveform support, b means inadequate detector-run or uncleaned interval coverage, '
        'c means cleaning alone drops coverage below 70%, e means missing calibration embedding or component center, and f includes fewer than eight vectors or other undefined components. '
        'The window engine has no τ warm-up gate, so d is zero. This whole-window adaptation of a and b is distinct from the continuous point-in-time rule.', '',
        '### Stored waveform clock audit', '',
        'Sample support and filtering use the declared native waveform rate, with a positive-timestamp-delta fallback only when no native rate is available. '
        'The timestamp axis is retained exactly. Duplicate stamps never multiply support and sparse burst timestamps are not spread over a guessed clock. '
        'The table compares native rate with the reciprocal median positive timestamp spacing and counts segment disagreements beyond 2%. '
        'WAUC E4 has dense sample arrays with many duplicate/bursty time stamps, while its masks can remain entirely zero. '
        'Consequently a includes gaps in the stored clock representation there and must not be interpreted as proof of absent acquisition. '
        'The existing beat extraction also depends on these clocks and run boundaries. Valid waveform recovery on that representation cannot be established by treating packet-arrival spacing as a new sample rate. '
        'Full per-segment clock diagnostics are in missing.json.', '',
        mdtable(clock_summary, ['corpus','segments','median_native_hz','median_positive_delta_rate_hz','median_duplicate_pct','segments_rate_mismatch','median_unmasked_pct']), '',
        '### Reconciliation with the design-review numbers', '',
        'The following table uses the paper coverage convention: first channel, primary construct only, equal folds within unit and equal units within corpus. '
        'It reproduces the PPG datasets selected by that convention. WESAD and VerBIO use ECG as their first channel in the paper, so their wrist channels belong in the full audit below rather than this reconciliation table. '
        'Differences from the full tables follow from exposure weighting, both AffectiveROAD wrists, and inclusion of every labelled construct.', '',
        mdtable(primary, ['corpus','site','construct','units','undefined_pct'] + [c + '_pct' for c in CAUSES]), '',
        '## Continuous τ30 attribution', '']
    for role, title in [('cond','Task'),('rest','Evaluation rest'),('calib_fit','Calibration fit')]:
        lines += [f'### {title}', '', mdtable([r for r in continuous if r['role'] == role], cols), '']
    lines += ['## Windowed W30 attribution including omitted windows', '']
    for role, title in [('cond','Task'),('rest','Evaluation rest'),('calib_fit','Calibration fit')]:
        lines += [f'### {title}', '', mdtable([r for r in windows if r['role'] == role], cols[:4] + ['stored'] + cols[4:]), '']
    lines += ['## Waveform recoverability', '',
        'Thresholds were fixed in the new script before reading quality results. Each b/c episode is split by intersecting recording-clock 10 s bins. '
        'Every intersected bin is measured, including episodes shorter than 10 s. Bins and their trailing 30 s context are cached once per recording/channel, while exposure-weighted classification retains fold attribution. '
        'Episodes have exact bounds and their segment metrics in scratch episodes.json. The quality cache retains the dominant frequency, spectral share, every pulse-template correlation, median and tenth percentile correlation, pulse count and support fraction.', '',
        'The spectrum is a linearly detrended Hann periodogram. Its denominator is power at 0.5–8 Hz. The numerator is power within ±0.15 Hz of the strongest 0.7–3 Hz peak and its second harmonic. '
        'Independent diagnostic peaks are found after a third-order 0.5–8 Hz filter, with minimum spacing 0.60/f_peak and prominence 0.20 filtered SD. '
        'Pulses between neighboring peak midpoints are resampled to 64 phase points, centered and normalized, then correlated with their segment median template. These diagnostic peaks are never used as repaired beats.', '',
        'Probably recoverable requires ≥95% unmasked finite sample support, no gap exceeding 0.10 s plus one sample period, at least five complete pulses, spectral share ≥0.60 and median template correlation ≥0.80. '
        'Unusable means insufficient support, a flat waveform, fewer than five pulses, spectral share <0.35 or median correlation <0.50. Other segments are ambiguous. '
        'Microgaps permitted by this diagnostic are locally interpolated only for quality calculation. These are fixed engineering screens without trained probabilities. A periodic movement artifact can pass both quality measures, so probably recoverable does not establish beat accuracy.', '',
        mdtable(recover, ['corpus','site','role','cause','seconds','probably_recoverable','ambiguous','unusable','probable_pct']), '',
        '## Simultaneous ECG checks', '',
        'Pairing requires both channels to have same_hardware_clock, author_synchronised or offset_applied metadata and stored ECG beats on that recording. '
        'A constant pulse delay is estimated per recording from the median PPG peak minus preceding R peak among delays 80–500 ms, requiring 20 candidates. '
        'After subtracting it, one-to-one nearest matching uses ±100 ms. ECG freshness means a detected R peak in the preceding 3 s. ECG coverage means ≥70% of the trailing 30 s covered by causally accepted ECG intervals. '
        'Paired seconds are deduplicated across folds within role/construct/cause. Separate cause rows may still describe the same physical second when folds disagree. '
        'Beat precision and recall are descriptive detector agreement, using beats whose closing second lies in the attributed exposure. Timing and interval errors are medians of recording-level medians. '
        'A fitted median removes constant delay and some constant clock offset. It cannot verify drifting clocks or establish ECG annotation accuracy. Unmatched ECG counts also depend on ECG detector quality.', '',
        mdtable([p for p in pairs if p['cause'] in ['b','c'] and p['quality'] == 'all'], ['corpus','channel','role','cause','seconds','aligned_seconds','agreement_seconds','ecg_recent_pct',
            'ecg_coverage70_pct','precision_pct','recall_pct','median_record_delay_ms','median_record_abs_error_ms','median_record_interval_error_ms']), '',
        'The following task-only paired panel checks the local quality classification. It includes all task constructs and only rows with aligned ECG exposure. '
        'Agreement still assesses the original stored PPG beats. A high-quality segment can have few correct original peaks, which is the precise opportunity an alternate detector would need to validate.', '',
        mdtable([p for p in pairs if p['cause'] in ['b','c'] and p['quality'] != 'all' and p['role'] == 'cond' and p['aligned_seconds'] > 0],
            ['corpus','channel','cause','quality','aligned_seconds','ecg_coverage70_pct','precision_pct','recall_pct','median_record_interval_error_ms']), '',
        'ECG comparisons for defined seconds and all other causes, plus alignment exclusions and per-recording counts, are in missing.json. '
        'MAUS Infiniti finger PPG shares the ECG clock. MAUS PixArt wrist PPG remains unaligned. VerBIO PPT recordings permit pairing, while phase-local unaligned RELAX/PREP recordings are excluded. '
        'Other eligible stored pairs are evaluated by the same metadata rule rather than assumed synchronized.', '',
        pairtext, '',
        '## One repair and the amount of time at stake', '',
        'Recommend one controlled trial of an alternate PPG peak detector on waveform-quality-qualified failed episodes, preserving masks and run boundaries. '
        'It should act only when the original detector/interval path fails and the fixed quality screen admits the waveform. Keep the current cleaning and warm-up rules in the trial. '
        'Do not shorten warm-up or relax interval rejection on this audit alone. No change has been implemented in the pipeline.', '',
        'The probably-recoverable column below is a local quality opportunity ceiling. The stricter ceiling requires all four 10 s bins covering the preceding 30 s to pass, an existing personal calibration and a mature original engine run. '
        'It conservatively excludes potential calibration rescue, startup rescue and spillover benefits after a failed episode. It still assumes a replacement detector can produce accurate connected intervals and enough geometry vectors. '
        'Measured expected gain is unidentified because no alternate detector was tested. The 50% yield column gives a transparent planning scenario, equal to half the strict ceiling, not an observed result or a fitted recovery probability. '
        'Zero strict opportunity means no supported gain under this conservative screen, rather than proof that all possible repairs fail.', '',
        mdtable(gains, ['corpus','site','construct','task_seconds','missing_seconds','probable_seconds','strict_seconds','probable_cap_pp','strict_cap_pp','conditional_50pct_yield_pp']), '',
        opportunity_text, '',
        'Fix the alternate detector and its selection rules using training-family ECG or independent pulse annotations. Hold out complete devices/families, including wrist E4, VitaStress and MAUS PixArt where alignment first requires independent verification. '
        'Validate missed and extra beats, interval errors and preserved variability against independently checked aligned ECG, with blinded manual waveform adjudication on non-ECG corpora. '
        'Rebuild every index and HR/HRV comparator from the same repaired PPG beats. Report original common-support accuracy, accuracy on newly recovered seconds and full recorded-time task sensitivity. '
        'Include calibration failures and whole tasks with no score in deployment denominators. Evaluate paired gain in valid task time, false alarms per recorded and evaluable hour, and causal latency. '
        'A material target is ≥10 percentage points more valid task time or ≥25% less missing time in at least two independent wrist families, without more than 0.01 common-support AUROC loss or increased beat error.', '',
        '## Plot inspection and verification', '',
        f'{len(allplots)} plots were selected by a fixed SHA-256 ordering, with up to two waveform-quality extremes per corpus/cause. '
        'Plots show waveform, stored PPG/ECG peaks, spectra and median pulse templates. All are stored only under the permitted scratch directory and were inspected before this report was finalized.', '',
        str(review['observations']), '',
        'Synthetic checks cover waveform-support integration, attribution precedence, a known periodic pulse, white-noise rejection, a known pulse delay and one-to-one matching. '
        'All reconstructed continuous engine gates and every saved window coverage/beat count agree with stored results. Cause counts partition every undefined observation. '
        'Residual engine-staleness cases are distinguished from post-gate D failures. Every residual post-gate D failure was independently checked and has fewer than six effective geometry vectors. '
        'All discovered PPG corpora completed and JSON contains no NaN/Infinity. The report contains no semicolons and ends in DONE.', '',
        '## Scope and limitations', '',
        mdtable([dict(corpus=r['corpus'], **r['inventory']) for r in results], ['corpus','manifest_recording_channels','represented_recording_channels','manifest_statuses']), '',
        'The continuous audit denominator contains every labelled PPG second present in the supplied outputs. Units discarded before stream generation for fewer than 40 calibration intervals are absent from those outputs and cannot be assigned a stored second. '
        'The inventory above makes that selection visible. The window reconstruction includes all supplied spans for surviving units, including recordings with no intervals. '
        'SenseCobot has a configured PPG channel but no PPG rows in the continuous outputs. It therefore has no eligible PPG denominator in this requested audit. '
        'K-EmoCon has no evaluation-rest seconds. Other absent role/construct combinations have zero denominator and are omitted, not scored as zero missingness.', '',
        'A 10 s quality screen measures local periodicity and pulse consistency, not reliable HRV or mental state. Short episodes share a longer raw segment. '
        'Quality and availability are associated with device, motion and protocol. No physiological state is inferred from missingness. '
        'Calibration can itself be damaged by upstream losses and takes precedence only after the specified waveform, detector, cleaning and warm-up causes. '
        'The JSON residual_details field describes f for each corpus. Missing references and insufficient vectors are distinguished from source absence. '
        'The strict opportunity ceiling is intentionally conditional and is not a repaired-pipeline performance estimate.', '',
        '```bash',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=runs/tmp python scripts/iter10_missing.py --audit',
        '# Inspect scratch plot_sheet_*.png and preserve the inspection in scratch plot_review.json',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=runs/tmp python scripts/iter10_missing.py --report',
        '```', '',
        'The audit uses one process and one numerical thread. New files are limited to this script, MISSING.md, missing.json and scratch. '
        'No package installation, raw-store write, existing-result modification or salt-file read was performed.', '', 'DONE']
    text = '\n'.join(lines) + '\n'
    assert ';' not in text and text.splitlines()[-1] == 'DONE'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'MISSING.md').write_text(text)
    print(f'Report complete: {total:,} seconds, {sum(x["total"] for x in windows):,} intended windows', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--corpora', nargs='+')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    synthetic_checks()
    corpora = a.corpora or discover()
    results = []
    for c in corpora:
        rp = SCRATCH / c / 'result.json'
        if a.audit and (a.force or not rp.exists()): result = audit_corpus(c)
        else:
            assert rp.exists(), f'Run --audit first: {c}'
            result = json.loads(rp.read_text())
            assert result['version'] == VERSION
        results.append(result)
    if a.audit:
        print('Plot sheets: ' + ', '.join(sheets(results)), flush=True)
    if a.report:
        assert corpora == discover(), 'Final report must cover every discovered PPG corpus'
        report(results)


if __name__ == '__main__': main()
