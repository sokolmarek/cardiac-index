"""label_free_view tests (spec section 7.1): view contents, reference_segment,
hash stability, Sentinel allowlist/hash refusal."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data import tier_s as ts
from src.data.label_free_view import (
    ALLOWED_COLUMNS,
    build_label_free_view,
    check_label_free_input,
    view_manifest_hash,
)


def _channel(cid="chest_ecg"):
    return ts.ChannelRecord(
        channel_id=cid, segment_id="seg0", kind="ecg", source_modality="ecg",
        device="dev", device_class="chest_ecg_research", site="chest",
        site_status="documented", tier_kind="raw_waveform", release_processing=[],
        rate_documented_hz=700.0, rate_observed_hz=700.0,
        rate_observed_method="median_dt", rate_status="documented=observed",
        units="mV", units_status="release_stated", dtype="float32", n_samples=700,
        t0_recording_clock_s=0.0, t1_recording_clock_s=1.0, t0_device_clock_s=0.0,
        clock_id="c1", alignment_status="same_hardware_clock",
        channel_state="present", timestamps_source="synthesized_uniform",
        mask_codes_present=[0], role="peripheral")


def _events():
    def make(eid, kind, phase, onset=0.0, offset=None, u=0.0, leak="none"):
        return ts.EventRecord(
            event_id=eid, onset_s=onset, offset_s=offset, kind=kind,
            label_a="stress" if phase == "challenge" else "baseline",
            phase_b=phase, challenge_type="tsst", source="marker",
            onset_uncertainty_s=u, onset_uncertainty_source="hardware_marker",
            element_index=1, repetition_index=1, anchor_eligible=False, leak_risk=leak)
    return [
        make("boundary", "session_boundary", "baseline", offset=1.0),
        make("m1", "marker", None, onset=0.5),
        make("m_beep", "marker", None, onset=0.6, leak="presence_identifies_condition"),  # v1.0.8
        make("element", "protocol_element", "challenge", offset=1.0),
        make("selfrep", "self_report", None, onset=0.9),
    ]


def _corpus(tmp_path):
    root = tmp_path / "ACME"
    rec_dir = root / "signals" / "pid01" / "sid01" / "rid01"
    key = ("chest_ecg", "seg0")
    ts.write_recording(
        rec_dir,
        ts.RecordingMeta(native_tier_status="native", clock_origin={},
                         raw_files=[{"path": "raw/highstress_x.pkl", "sha256": "b" * 64}]),
        [_channel()], {key: np.zeros(700, dtype=np.float32)},
        {key: np.zeros(700, dtype=np.uint8)}, {}, _events(),
        [ts.LabelRow("selfrep", "tlx_mental", 3.0, "TLX", "v1", "marker")])
    return root


def test_view_contents_and_reference_segment(tmp_path):
    view, manifest_hash = build_label_free_view(_corpus(tmp_path))
    rec = view / "signals" / "pid01" / "sid01" / "rid01"
    assert (rec / "chest_ecg.seg0.npy").exists() and (rec / "chest_ecg.seg0.mask.npy").exists()
    assert (rec / "channels.parquet").exists()
    assert not (rec / "labels.parquet").exists()
    # ruling Q4: recording.json is included minus raw_files[].path (sha256 kept)
    meta = json.loads((rec / "recording.json").read_text(encoding="utf-8"))
    assert meta["raw_files"] == [{"sha256": "b" * 64}]
    assert meta["native_tier_status"] == "native"
    assert "highstress" not in json.dumps(meta)  # label-bearing path stripped
    events = pd.read_parquet(rec / "events.parquet")
    assert set(events["kind"]) == {"session_boundary", "marker"}
    for dropped in ("label_a", "phase_b", "challenge_type"):
        assert dropped not in events.columns
    ref = dict(zip(events["event_id"], events["reference_segment"]))
    assert ref == {"boundary": True, "m1": False}  # baseline boundary only
    manifest = (view / "MANIFEST.json").read_text()
    assert "m_beep" not in set(events["event_id"])  # v1.0.8: presence-identifying marker dropped
    assert '"n_events_kept": 2' in manifest and '"n_events_dropped": 3' in manifest
    assert '"n_presence_markers_dropped": 1' in manifest
    assert manifest_hash == view_manifest_hash(view)


def test_view_hash_stable_across_rebuilds(tmp_path):
    _, hash_one = build_label_free_view(_corpus(tmp_path / "run1"))
    _, hash_two = build_label_free_view(_corpus(tmp_path / "run2"))
    assert hash_one == hash_two


def test_sentinel_allowlist_refusal():
    check_label_free_input({"columns": sorted(ALLOWED_COLUMNS)})
    with pytest.raises(ValueError, match="outside the section-7.1 allowlist"):
        check_label_free_input({"columns": ["channel_id", "condition_original"]})
    with pytest.raises(ValueError, match="hash mismatch"):
        check_label_free_input({"columns": [], "view_manifest_hash": "0" * 64},
                               expected_view_manifest_hash="f" * 64)
    check_label_free_input({"columns": ["channel_id"], "view_manifest_hash": "f" * 64},
                           expected_view_manifest_hash="f" * 64)


def test_view_hash_streaming_matches_reference(tmp_path):
    """2026-09-21: _hash_files/_view_manifest_hash re-implemented as a
    string-only scandir walk (the Path materialisation needed ~46 GB on the
    14 M-file view). Digest must equal the original rglob/sorted(Path)
    implementation, including PurePath parts ordering ('A' < 'A-c'),
    MANIFEST.json exclusion and directory symlinks not followed."""
    import hashlib, os
    from pathlib import Path
    from src.data import label_free_view as lfv

    def ref(root, corpora=None):
        root = Path(root)
        if corpora:
            files = sorted({p for c in corpora for p in (root / c).rglob("*")
                            if p.is_file() and p.name != "MANIFEST.json"})
        else:
            files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
        d = hashlib.sha256()
        for p in files:
            d.update(str(p.relative_to(root)).encode()); d.update(b"\x00"); d.update(p.read_bytes())
        return d.hexdigest()

    for rel, b in [("A/x.parquet", b"1"), ("A/sub/y.parquet", b"22"), ("A/MANIFEST.json", b"m"),
                   ("A-c/z", b"3"), ("B/a b/q.bin", os.urandom(3_000_000)), ("C/deep/er/f", b"")]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b)
    os.symlink(tmp_path / "A", tmp_path / "loop", target_is_directory=True)
    assert lfv._hash_files(tmp_path) == ref(tmp_path)
    assert lfv.view_manifest_hash(tmp_path, None) == ref(tmp_path)
    assert lfv.view_manifest_hash(tmp_path, ["C", "A"]) == ref(tmp_path, ["A", "C"])
