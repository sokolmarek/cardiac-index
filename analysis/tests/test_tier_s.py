"""Tier S shared-library tests (Phase A): round-trip, mask codes, .t.npy
rule, opaque ids, participant-authored text refusal."""

import dataclasses

import numpy as np
import pytest

from src.data import tier_s as ts


def _channel(rate_status="documented=observed", ts_source="synthesized_uniform"):
    return ts.ChannelRecord(
        channel_id="chest_ecg", segment_id="seg0", kind="ecg",
        source_modality="ecg", device="dev", device_class="chest_ecg_research",
        site="chest", site_status="documented", tier_kind="raw_waveform",
        release_processing=[], rate_documented_hz=700.0, rate_observed_hz=700.0,
        rate_observed_method="median_dt", rate_status=rate_status, units="mV",
        units_status="release_stated", dtype="float32", n_samples=700,
        t0_recording_clock_s=0.0, t1_recording_clock_s=1.0, t0_device_clock_s=0.0,
        clock_id="c1", alignment_status="same_hardware_clock",
        channel_state="present", timestamps_source=ts_source,
        mask_codes_present=[0, 1], role="peripheral")


def _meta():
    return ts.RecordingMeta(
        native_tier_status="native",
        clock_origin={"absolute_time_status": "relative_only",
                      "reference_clock_id": "c1", "reference_choice": "convention"},
        raw_files=[{"path": "raw/x.pkl", "sha256": "a" * 64}],
        session_structure="continuous_session", adapter_sha="f" * 40)


def _event():
    return ts.EventRecord(
        event_id="e1", onset_s=0.0, offset_s=1.0, kind="protocol_element",
        label_a="baseline", phase_b="baseline", challenge_type=None, source="marker",
        onset_uncertainty_s=0.0, onset_uncertainty_source="hardware_marker",
        element_index=1, repetition_index=1, anchor_eligible=True, leak_risk="none")


def _write(tmp_path, channel, mask, t=None, events=None, labels=None, **kw):
    key = (channel.channel_id, channel.segment_id)
    values = np.zeros(channel.n_samples, dtype=np.float32)
    return ts.write_recording(
        tmp_path / "rec", _meta(), [channel], {key: values}, {key: mask},
        {key: t} if t is not None else {},
        [_event()] if events is None else events,
        [ts.LabelRow("e1", "tlx_mental", 3.0, "TLX", "v1", "marker")] if labels is None else labels,
        **kw)


def test_round_trip(tmp_path):
    mask = np.zeros(700, dtype=np.uint8)
    mask[5] = 1
    t = np.linspace(0, 1, 700)
    rec = ts.read_recording(_write(tmp_path, _channel(), mask, t=t))
    assert rec.meta.native_tier_status == "native"
    assert rec.meta.raw_files == [{"path": "raw/x.pkl", "sha256": "a" * 64}]
    assert rec.channels == [_channel()]  # full dataclass equality through parquet
    key = ("chest_ecg", "seg0")
    np.testing.assert_array_equal(rec.masks[key], mask)
    np.testing.assert_array_equal(rec.arrays[key], np.zeros(700, dtype=np.float32))
    np.testing.assert_allclose(rec.timestamps[key], t)
    assert rec.events[0].event_id == "e1" and rec.events[0].anchor_eligible is True
    assert rec.labels[0].item == "tlx_mental" and rec.labels[0].label_provenance == "marker"


def test_mask_dtype_and_code_validation(tmp_path):
    with pytest.raises(ValueError, match="uint8"):
        _write(tmp_path / "a", _channel(), np.zeros(700, dtype=np.int64))
    bad = np.zeros(700, dtype=np.uint8)
    bad[0] = 7  # codes are 0-6 only (spec §1 L35)
    with pytest.raises(ValueError, match="0-6"):
        _write(tmp_path / "b", _channel(), bad)


@pytest.mark.parametrize("status", ["irregular", "documented≠observed", "export_grid"])
def test_t_npy_mandatory_rate_status(tmp_path, status):
    tag = status.replace("=", "_").replace("≠", "neq")
    ok_mask = np.zeros(700, dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\.t\.npy"):
        _write(tmp_path / ("no_" + tag), _channel(rate_status=status), ok_mask)
    out = _write(tmp_path / ("yes_" + tag), _channel(rate_status=status),
                 ok_mask, t=np.linspace(0, 1, 700))
    assert (out / "chest_ecg.seg0.t.npy").exists()


def test_t_npy_mandatory_release_timestamps(tmp_path):  # L35 timestamps_source=release
    with pytest.raises(ValueError, match=r"\.t\.npy"):
        _write(tmp_path, _channel(ts_source="release"), np.zeros(700, dtype=np.uint8))


def test_opaque_id_determinism_and_salt_refusal(tmp_path):
    salt = "s" * 32
    a1, a2, b, c = (ts.opaque_id("S2", salt), ts.opaque_id("S2", salt),
                    ts.opaque_id("S3", salt), ts.opaque_id("S2", "t" * 32))
    assert a1 == a2 and a1 != b and a1 != c and len(a1) == 64
    with pytest.raises(FileNotFoundError):
        ts.load_id_salt(tmp_path / "missing.txt")
    empty = tmp_path / "salt.txt"
    empty.write_text("  \n")
    with pytest.raises(ValueError):
        ts.load_id_salt(empty)
    good = tmp_path / "good.txt"
    good.write_text("pg13" * 8)
    assert ts.load_id_salt(good) == "pg13" * 8


def test_label_pattern_refusal():
    ts.assert_ids_opaque(["abc123", "def456"], ["stress", "amusement"])  # passes
    with pytest.raises(ValueError, match="label-bearing"):
        ts.assert_ids_opaque(["sub_highstress_2"], ["HighStress"])  # case-insensitive
    with pytest.raises(ValueError, match="empty"):
        ts.assert_ids_opaque(["  "], [])


def test_forbidden_text_column_refusal(tmp_path):
    event = _event()
    event.Description = "participant felt tired"  # e.g. Dryad free text (L42)
    with pytest.raises(ValueError, match="participant-authored"):
        _write(tmp_path, _channel(), np.zeros(700, dtype=np.uint8), events=[event],
               forbidden_text_columns={"Description", "notes_free_text"})


def test_write_recording_refuses_label_bearing_ids_by_default(tmp_path):
    # review R7 adversarial: no opt-in — write_recording enforces opacity
    bad = dataclasses.replace(_channel(), channel_id="highstress_subject")
    with pytest.raises(ValueError, match="label-bearing"):
        _write(tmp_path / "a", bad, np.zeros(700, dtype=np.uint8))
    with pytest.raises(ValueError, match="label-bearing"):  # directory component
        _write(tmp_path / "sub_highstress", _channel(), np.zeros(700, dtype=np.uint8))
    for pid in ("p_load2", "subj_male07", "p_age3"):  # default regex list
        with pytest.raises(ValueError, match="label-bearing"):
            _write(tmp_path / pid / "s01", _channel(), np.zeros(700, dtype=np.uint8))


def test_write_recording_caller_id_patterns(tmp_path):
    ok = _write(tmp_path / "pid01" / "s01", _channel(), np.zeros(700, dtype=np.uint8))
    assert (ok / "channels.parquet").exists()
    stroop = dataclasses.replace(_channel(), channel_id="c_stroop")
    with pytest.raises(ValueError, match="label-bearing"):
        _write(tmp_path / "pid02" / "s01", stroop, np.zeros(700, dtype=np.uint8),
               forbidden_id_patterns={"stroop"})


def test_write_recording_refuses_participant_notes_by_default(tmp_path):
    event = _event()
    event.notes = ("Participant said: I feel extremely anxious about my "
                   "diagnosis, my SSN is 123-45-6789")
    # default authored_by=None: refused without any declaration (R7 delta)
    with pytest.raises(ValueError, match="explicit authored_by"):
        _write(tmp_path, _channel(), np.zeros(700, dtype=np.uint8), events=[event])
    event.authored_by = "adapter"  # even declared adapter text is refused if it reads as participant speech/PII
    with pytest.raises(ValueError, match="participant-authored/reported speech"):
        _write(tmp_path / "declared", _channel(), np.zeros(700, dtype=np.uint8), events=[event])
    event.notes = "onset taken from the marker channel; offset = next marker (adapter note)"
    out = _write(tmp_path / "ok", _channel(), np.zeros(700, dtype=np.uint8),
                 events=[event])
    assert ts.read_recording(out).events[0].notes.startswith("onset taken")


def test_recording_meta_vocabularies():  # ADABASE acceptance C3
    with pytest.raises(ValueError, match="session_structure"):
        dataclasses.replace(_meta(), session_structure="continuous_single_session")
    with pytest.raises(ValueError, match="reference_choice"):
        ts.RecordingMeta(native_tier_status="native",
                         clock_origin={"absolute_time_status": "relative_only",
                                       "reference_choice": "documented"})


def test_channel_rate_triple_must_be_uniform_across_segments():  # L29; NVM-P001 crash guard
    a = _channel()
    ok = dataclasses.replace(a, segment_id="seg1", t0_recording_clock_s=300.0,
                             t1_recording_clock_s=301.0)
    ts.assert_channel_rate_uniform([a, ok])
    nan = dataclasses.replace(a, rate_observed_hz=float("nan"))
    nan2 = dataclasses.replace(nan, segment_id="seg1", t0_recording_clock_s=300.0,
                               t1_recording_clock_s=301.0)
    ts.assert_channel_rate_uniform([nan, nan2])  # NaN == NaN (unreported/None rate rows)
    with pytest.raises(ts.ChannelRateNonUniformError, match="chest_ecg"):
        ts.assert_channel_rate_uniform([a, dataclasses.replace(ok, rate_observed_hz=700.5)])
    with pytest.raises(ts.ChannelRateNonUniformError, match="rate_status"):
        ts.assert_channel_rate_uniform([a, dataclasses.replace(ok, rate_status="documented≠observed")])
    with pytest.raises(ts.ChannelRateNonUniformError, match="rate_observed_method"):
        ts.assert_channel_rate_uniform([a, dataclasses.replace(ok, rate_observed_method="grid")])


def test_write_recording_refuses_nonuniform_channel_rate(tmp_path):  # guard runs on every write
    a = _channel()
    b = dataclasses.replace(a, segment_id="seg1", t0_recording_clock_s=300.0,
                            t1_recording_clock_s=301.0, rate_observed_hz=699.0)
    keys = {("chest_ecg", k) for k in ("seg0", "seg1")}
    with pytest.raises(ts.ChannelRateNonUniformError, match="chest_ecg"):
        ts.write_recording(tmp_path / "r", _meta(), [a, b],
                           {k: np.zeros(700) for k in keys},
                           {k: np.zeros(700, np.uint8) for k in keys}, {}, [], [])


def test_segments_of_one_channel_must_be_disjoint():  # D1; MAUS acceptance R3 ruling
    a = _channel()
    touching = dataclasses.replace(a, segment_id="seg1", t0_recording_clock_s=1.0,
                                   t1_recording_clock_s=2.0)
    ts.assert_segments_disjoint([a, touching])  # t1 == next t0 is allowed
    other = dataclasses.replace(a, channel_id="wrist_eda", t0_recording_clock_s=0.5,
                                t1_recording_clock_s=1.5)
    ts.assert_segments_disjoint([a, other])  # different channels may overlap
    overlap = dataclasses.replace(a, segment_id="seg1", t0_recording_clock_s=0.9,
                                  t1_recording_clock_s=2.0)
    with pytest.raises(ValueError, match="overlap on the recording clock"):
        ts.assert_segments_disjoint([overlap, a])  # order-independent


def test_apply_ibi_density_floor_marks_sparse_segments_collapsed():
    """D6 (v1.0.9): ibi segments below 0.5 beats/s become present_collapsed; dense
    ones, non-ibi kinds and present_invalid rows are untouched."""
    from src.data.tier_s import IBI_COLLAPSE_FLOOR_BPS, apply_ibi_density_floor
    assert IBI_COLLAPSE_FLOOR_BPS == 0.5
    rows = []
    for seg, kind, n, span, state in (("sparse", "ibi", 10, 100.0, "present"),
                                      ("dense", "ibi", 90, 100.0, "present"),
                                      ("invalid", "ibi", 1, 100.0, "present_invalid"),
                                      ("hr", "hr", 10, 100.0, "present")):
        rows.append(dataclasses.replace(_channel(), channel_id="x", segment_id=seg, kind=kind, n_samples=n,
                                        t0_recording_clock_s=0.0, t1_recording_clock_s=span, channel_state=state))
    assert apply_ibi_density_floor(rows) == ["x.sparse"]
    assert [r.channel_state for r in rows] == ["present_collapsed", "present", "present_invalid", "present"]
    assert apply_ibi_density_floor(rows) == []  # idempotent
