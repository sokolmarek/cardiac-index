"""Tier S — signal tier of the harmonized store (spec §1).

Vocabularies transcribed from docs/HARMONIZATION_SPEC_v1.md DRAFT 2a; each
constant cites its spec line. Nothing here resamples, filters or normalizes
(spec §1 rules, L46). Phase A delivers the shared library only.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

# spec §1 L11 (D1): how the channel was obtained.
KNOWN_TIER_KINDS = frozenset({
    "raw_waveform", "released_processed", "derived_1hz", "derived_event",
    "feature_only", "unreadable",
})
# spec §1 L11 (D1): what the authors did before release.
RELEASE_PROCESSING = frozenset({
    "resampled", "filtered", "baseline_corrected", "z_scored", "joined", "chunked",
})
# spec §1 L29 (D2 L12); "documented≠observed" rule on L29 (>0.5% rel or >1% deficit).
RATE_STATUS = frozenset({
    "documented=observed", "documented≠observed", "export_grid", "irregular", "unknown",
})
UNITS_STATUS = frozenset({  # spec §1 L30
    "release_stated", "formula_documented_not_applied",
    "vendor_convention_assumed", "unknown",
})
ALIGNMENT_STATUS = frozenset({  # spec §1 L31
    "same_hardware_clock", "author_synchronised", "unaligned",
})
ALIGNMENT_OFFSET_PREFIX = "offset_applied:"  # spec §1 L31: "offset_applied:<event_id>"
CHANNEL_STATE = frozenset({"present", "present_invalid", "present_collapsed"})  # L32 (D6 L16)

# spec §1 L35: sample-level validity mask (uint8). Unobserved time exists
# only between segments and is never a mask value (L35).
MASK_CODES = {
    "valid": 0,
    "nan_in_release": 1,
    "clipped_or_railed": 2,
    "out_of_documented_range": 3,
    "flat_dropout": 4,
    "author_flagged_invalid": 5,
    "placeholder": 6,
}
MASK_CODE_NAMES = {code: name for name, code in MASK_CODES.items()}

EVENT_KINDS = frozenset({  # spec §1 L38 (D4 L14)
    "protocol_element", "marker", "self_report", "self_report_span",
    "episode_report", "performance", "work_shift", "sleep_period",
    "activity_bout", "session_boundary", "sync_offset", "artefact_note",
})
EVENT_SOURCES = frozenset({  # spec §1 L38 (D4 L14)
    "marker", "filename", "timestamp", "manifest", "inferred", "reconstructed",
})
ONSET_UNCERTAINTY_SOURCES = frozenset({  # spec §1 L39
    "hardware_marker", "manifest", "author_stated", "adapter_estimated", "unknown",
})
LEAK_RISK = frozenset({"none", "duration_derived", "label_derived_boundary", "tag_derived",
                       "presence_identifies_condition"})  # L40 (+ v1.0.8: HPO-CLD Beep/Confirm)
NATIVE_TIER_STATUS = frozenset({  # spec §1 L44 (recording.json)
    "native", "released_processed_only", "derived_only", "feature_only",
    "unreadable", "reconstruction_required",
})
ABSOLUTE_TIME_STATUS = frozenset({  # spec §0 D3 L13 (clock_origin)
    "real", "shifted_documented", "fake_undocumented",
    "not_acquisition_time", "relative_only",
})
REFERENCE_CHOICES = frozenset({"kb_documented", "convention"})            # spec v1.0.1 L31
SESSION_STRUCTURES = frozenset({"continuous_session", "multi_session", "trial_cut"})  # spec v1.0.1 L23
SITES = frozenset({  # spec §1 L28
    "chest", "trapezius", "eyes", "abdomen", "wrist_nd", "wrist_d", "wrist_unknown", "finger",
    "earlobe", "forehead", "scalp", "face", "arm", "palm", "other",  # palm: v1.0.6
    "wrist_l", "wrist_r",  # v1.0.10: laterality documented, dominance NOT STATED (AffectiveROAD)
})
ROLES = frozenset({"peripheral", "neural_reference", "behavioural", "device_quality"})  # spec §1 L32 (+ v1.0.4)

SIGNAL_KINDS = frozenset({  # spec §1 L27: physiological quantity
    "ecg", "ppg", "eda", "resp", "skt", "acc", "gyro", "emg", "eeg", "gaze",
    "hr", "ibi", "bp", "spo2", "steps", "bioimpedance", "other",
})
SOURCE_MODALITIES = frozenset({"ecg", "ppg", "unknown", "n/a"})  # spec §1 L27
SITE_STATUS = frozenset({"documented", "not_stated"})  # spec §1 L28
TIMESTAMPS_SOURCE = frozenset({"release", "synthesized_uniform", "none_ordinal"})  # spec §1 L35 (+ v1.0.5)
SYNC_LOCALIZATION = frozenset({  # spec §0 D3 L13 (sync_offset event rows)
    "known_side", "unknown_side", "per_session_estimated", "assumed",
})
LABEL_PROVENANCE = frozenset({  # spec §0 D5 L15 (+ v1.0.3 release_table)
    "marker", "tag_derived", "computed_from_items", "producer_unknown",
    "filename_encoded", "release_table", "experimenter_then_participant_validated",
    # Dryad nurse survey: model-proposed incidents were either validated and
    # labelled by the nurse or left explicitly unvalidated (batch 18).
    "model_proposed_then_participant_validated", "model_proposed_unvalidated",
})


def _require(value, vocab: frozenset, field_name: str) -> None:
    if value not in vocab:
        raise ValueError(f"{field_name} '{value}' not in {sorted(vocab)}")


@dataclass(frozen=True)
class Segment:
    """Contiguous run of samples; intervals between segments are unobserved,
    never filled (spec §1 L25, D1 L11)."""
    segment_id: str
    n_samples: int
    t0_recording_clock_s: float
    t1_recording_clock_s: float
    t0_device_clock_s: float | None = None

    def __post_init__(self) -> None:
        if self.n_samples < 0:
            raise ValueError("n_samples must be >= 0")
        if self.t1_recording_clock_s < self.t0_recording_clock_s:
            raise ValueError("segment end precedes its start")


@dataclass
class ChannelRecord:
    """One row of channels.parquet (one segment; spec §1 L26)."""
    channel_id: str
    segment_id: str
    kind: str
    source_modality: str
    device: str
    device_class: str
    site: str
    site_status: str
    tier_kind: str
    release_processing: list[str]
    rate_documented_hz: float | None
    rate_observed_hz: float | None
    rate_observed_method: str
    rate_status: str
    units: str
    units_status: str
    dtype: str
    n_samples: int
    t0_recording_clock_s: float
    t1_recording_clock_s: float
    t0_device_clock_s: float | None
    clock_id: str
    alignment_status: str
    channel_state: str
    timestamps_source: str
    mask_codes_present: list[int]
    role: str

    def __post_init__(self) -> None:
        _require(self.kind, SIGNAL_KINDS, "kind")
        _require(self.source_modality, SOURCE_MODALITIES, "source_modality")
        if self.kind in {"hr", "ibi"} and self.source_modality == "n/a":  # L27: mandatory
            raise ValueError("source_modality is mandatory for kind in {hr, ibi}")
        _require(self.site, SITES, "site")
        _require(self.site_status, SITE_STATUS, "site_status")
        _require(self.tier_kind, KNOWN_TIER_KINDS, "tier_kind")
        bad = set(self.release_processing) - RELEASE_PROCESSING
        if bad:
            raise ValueError(f"release_processing {sorted(bad)} not in {sorted(RELEASE_PROCESSING)}")
        _require(self.rate_status, RATE_STATUS, "rate_status")
        _require(self.units_status, UNITS_STATUS, "units_status")
        if self.alignment_status not in ALIGNMENT_STATUS and \
                not self.alignment_status.startswith(ALIGNMENT_OFFSET_PREFIX):  # L31
            raise ValueError(f"alignment_status '{self.alignment_status}' invalid")
        _require(self.channel_state, CHANNEL_STATE, "channel_state")
        _require(self.timestamps_source, TIMESTAMPS_SOURCE, "timestamps_source")
        _require(self.role, ROLES, "role")
        unknown_codes = [c for c in self.mask_codes_present if c not in MASK_CODE_NAMES]
        if unknown_codes:  # L35: codes 0–6 only
            raise ValueError(f"mask codes {unknown_codes} outside 0–6")
        if self.n_samples < 0 or self.t1_recording_clock_s < self.t0_recording_clock_s:
            raise ValueError("n_samples < 0 or segment end precedes start")

# Opaque ids (brief Phase A item 1; spec §1 L23). The salt file lives outside
# git; the helper REFUSES to run without it. The salt is never logged.
ID_SALT_PATH = Path("configs/harmonization/id_salt.txt")


def load_id_salt(path: Path | None = None) -> str:
    salt_path = Path(path) if path is not None else ID_SALT_PATH
    try:
        salt = salt_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise FileNotFoundError(
            f"id salt file missing or unreadable at {salt_path}; create it "
            "outside git before writing opaque ids (spec §1 L23)."
        ) from exc
    if not salt:
        raise ValueError(f"id salt file at {salt_path} is empty; refusing to hash ids.")
    return salt


def opaque_id(raw_id: str, salt: str) -> str:
    """Deterministic salted sha256 of a KB-declared id (spec §1 L23)."""
    return hashlib.sha256(f"{salt}\x00{raw_id}".encode("utf-8")).hexdigest()


# Default label-bearing id patterns (review R7; spec §1 L23). Condition
# words, workload levels and demographics must never survive in an id.
LABEL_BEARING_ID_PATTERNS = (
    r"stress", r"mw", r"load", r"cond", r"calm", r"neutral", r"relax",
    r"high", r"low", r"male", r"female", r"age\d",
)


def assert_ids_opaque(ids: Iterable[str], forbidden_tokens: Iterable[str]) -> None:
    """Refuse label-bearing ids (spec §1 L23; brief item 1).

    `forbidden_tokens` are a caller-declared REGEX list (binding ruling
    reports/m3/tiers_RULINGS.md "PLAN Q2-Q6") matched case-insensitively —
    Layer A condition strings, path stems such as UNIVERSE '<stress>_<mw>_<N>'.
    Offending positions listed, never the matched token.
    """
    patterns = [re.compile(str(t), re.IGNORECASE)
                for t in forbidden_tokens if str(t).strip()]
    for position, candidate in enumerate(ids):
        folded = str(candidate)
        if not folded.strip():
            raise ValueError(f"id at position {position} is empty")
        hits = sum(1 for pattern in patterns if pattern.search(folded))
        if hits:
            raise ValueError(
                f"id at position {position} matches {hits} label-bearing "
                "token(s); use opaque_id() or a KB-declared id (spec §1 L23)."
            )


@dataclass
class EventRecord:
    """One row of events.parquet (spec §1 L37); sync_offset rows also carry
    localization + evidence (L41, D3 L13). phase_b vocabulary is validated
    downstream against schema.KNOWN_PHASES."""
    event_id: str
    onset_s: float
    offset_s: float | None
    kind: str
    label_a: str | None
    phase_b: str | None
    challenge_type: str | None
    source: str
    onset_uncertainty_s: float
    onset_uncertainty_source: str
    element_index: int | None
    repetition_index: int | None
    anchor_eligible: bool
    leak_risk: str
    notes: str | None = None
    localization: str | None = None
    evidence: str | None = None
    # Who wrote `notes` (review R7 + delta; spec §1 L42). Default None: an
    # adapter that copies raw text into `notes` without declaring authorship
    # is refused; only an explicit authored_by="adapter" opt-in passes, and
    # even then the text must not look quoted/reported participant speech.
    authored_by: str | None = None

    def __post_init__(self) -> None:
        _require(self.kind, EVENT_KINDS, "kind")
        _require(self.source, EVENT_SOURCES, "source")
        _require(self.onset_uncertainty_source, ONSET_UNCERTAINTY_SOURCES, "onset_uncertainty_source")
        _require(self.leak_risk, LEAK_RISK, "leak_risk")
        if self.offset_s is not None and self.offset_s < self.onset_s:
            raise ValueError("offset_s precedes onset_s")
        u = self.onset_uncertainty_s  # L39: NaN = NOT STATED
        if u is not None and u == u and u < 0:  # u == u is False iff NaN
            raise ValueError("onset_uncertainty_s must be >= 0 or NaN")
        if self.kind == "sync_offset":
            _require(self.localization, SYNC_LOCALIZATION, "localization")
            if not str(self.evidence or "").strip():
                raise ValueError("sync_offset rows must carry evidence (D3 L13)")


@dataclass
class LabelRow:
    """One row of labels.parquet — multi-item self-reports (spec §1 L42)."""
    event_id: str
    item: str
    value: float
    scale: str
    scale_version: str | None
    label_provenance: str

    def __post_init__(self) -> None:
        _require(self.label_provenance, LABEL_PROVENANCE, "label_provenance")


@dataclass
class RecordingMeta:
    """recording.json contents (spec §1 L44). session_structure and
    clock_origin.reference_choice vocabularies per spec v1.0.1 (L23, L31);
    validated here since ADABASE acceptance C3 (values outside them slipped
    through unvalidated)."""
    native_tier_status: str
    clock_origin: dict
    devices: list = field(default_factory=list)
    rate_table: list = field(default_factory=list)
    decode_steps: list = field(default_factory=list)
    session_structure: str | None = None
    adapter_sha: str | None = None
    raw_files: list = field(default_factory=list)

    def __post_init__(self) -> None:
        _require(self.native_tier_status, NATIVE_TIER_STATUS, "native_tier_status")
        ats = (self.clock_origin or {}).get("absolute_time_status")
        if ats is not None:
            _require(ats, ABSOLUTE_TIME_STATUS, "clock_origin.absolute_time_status")
        ref = (self.clock_origin or {}).get("reference_choice")
        if ref is not None:
            _require(ref, REFERENCE_CHOICES, "clock_origin.reference_choice")
        if self.session_structure is not None:
            _require(self.session_structure, SESSION_STRUCTURES, "session_structure")
        for entry in self.raw_files:  # L44: raw_files[{path, sha256}]
            sha = str((entry or {}).get("sha256", ""))
            if not (entry or {}).get("path") or len(sha) != 64 or \
                    any(c not in "0123456789abcdef" for c in sha.lower()):
                raise ValueError("raw_files entries must carry path + 64-hex sha256")


@dataclass
class Recording:
    """In-memory bundle returned by read_recording (writer takes the parts)."""
    meta: RecordingMeta
    channels: list[ChannelRecord]
    arrays: dict
    masks: dict
    timestamps: dict
    events: list[EventRecord]
    labels: list[LabelRow]


# Content guard for `notes` (R7 delta): reported speech, first-person report
# markers and common PII shapes are refused even under authored_by="adapter".
_PARTICIPANT_SPEECH = re.compile(
    r"(participant (said|wrote|reported)|subject (said|wrote|reported)|\bI (feel|felt|am|was)\b|"
    r"\bmy (ssn|diagnosis|doctor|therapist)\b|\b\d{3}-\d{2}-\d{4}\b|[\"\u201c].{12,}[\"\u201d])",
    re.IGNORECASE)


IBI_COLLAPSE_FLOOR_BPS = 0.5  # D6 (v1.0.9): beat density floor = bootstrap-0 min_bpm 30 / 60


def apply_ibi_density_floor(channels: Iterable[ChannelRecord]) -> list[str]:
    """D6 (spec v1.0.9): an IBI/beat channel segment whose released density
    n_samples / (t1 - t0) is below IBI_COLLAPSE_FLOOR_BPS is `present_collapsed`,
    never `present`. Enforced by the shared library on every write so the rule is
    uniform across adapters (store QA sweep 2026-09-20 found 272 `present` segments
    below the floor in four corpora); `present_invalid` and segments already
    marked collapsed are left alone. Returns the "<channel_id>.<segment_id>" keys
    it changed, so the caller can record the fact in decode_steps."""
    changed: list[str] = []
    for record in channels:
        if str(record.kind) != "ibi" or record.channel_state != "present":
            continue
        span_s = float(record.t1_recording_clock_s) - float(record.t0_recording_clock_s)
        if span_s > 0 and int(record.n_samples) / span_s < IBI_COLLAPSE_FLOOR_BPS:
            record.channel_state = "present_collapsed"
            changed.append(f"{record.channel_id}.{record.segment_id}")
    return changed


class ChannelRateNonUniformError(ValueError):
    """spec §1 L29: one (rate_observed_hz, rate_status, rate_observed_method)
    triple per channel across its segments (NVM-P001 run-of-record crash guard)."""


def _rate_equal(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return (a != a and b != b) or a == b  # NaN == NaN: unreported/None rate rows are equal (L29)


def assert_channel_rate_uniform(channels: Iterable[ChannelRecord]) -> None:
    """L29 (spec §1): the rate columns are channel-level — one observed rate per
    channel, never per segment — so every segment row of one channel_id must
    carry the identical triple (rate_observed_hz, rate_status,
    rate_observed_method); NaN rate rows count as equal. Typed error naming the
    channel; the access layer's slice_channel already enforced this on read
    (acceptance R1) and the NVM-P001 run of record crashed there after 86
    core-h, so the guard now lives at write time."""
    by_channel: dict[str, list[ChannelRecord]] = {}
    for record in channels:
        by_channel.setdefault(str(record.channel_id), []).append(record)
    for channel_id, rows in by_channel.items():
        ref = rows[0]
        for record in rows[1:]:
            if not _rate_equal(ref.rate_observed_hz, record.rate_observed_hz) \
                    or ref.rate_status != record.rate_status \
                    or ref.rate_observed_method != record.rate_observed_method:
                raise ChannelRateNonUniformError(
                    f"{channel_id}: segments '{ref.segment_id}' and '{record.segment_id}' "
                    "disagree on the L29 rate triple (rate_observed_hz, rate_status, "
                    "rate_observed_method); spec L29 defines one observed rate per channel")


def assert_segments_disjoint(channels: Iterable[ChannelRecord]) -> None:
    """D1 (spec §1 L25; MAUS acceptance R3 ruling): the segments of one channel
    are contiguous runs with UNOBSERVED time between them, so on the recording
    clock they must not overlap (touching, t1 == next t0, is allowed). An
    adapter whose nominal placement overruns a slot must shift the later
    segments (documented in a decode_step + artefact_note), never emit an
    overlap — the check is exact, no tolerance."""
    by_channel: dict[str, list[ChannelRecord]] = {}
    for record in channels:
        by_channel.setdefault(str(record.channel_id), []).append(record)
    for channel_id, rows in by_channel.items():
        rows = sorted(rows, key=lambda r: (r.t0_recording_clock_s, r.t1_recording_clock_s))
        for prev, nxt in zip(rows, rows[1:]):
            if nxt.t0_recording_clock_s < prev.t1_recording_clock_s:
                raise ValueError(
                    f"{channel_id}: segments '{prev.segment_id}' "
                    f"[{prev.t0_recording_clock_s}, {prev.t1_recording_clock_s}] and "
                    f"'{nxt.segment_id}' [{nxt.t0_recording_clock_s}, {nxt.t1_recording_clock_s}] "
                    "overlap on the recording clock (D1: segments of one channel are disjoint)")


def write_recording(root, meta, channels, arrays, masks, timestamps, events,
                    labels, forbidden_text_columns=(), forbidden_id_patterns=()) -> Path:
    """Write one recording's §1 layout: channels.parquet (one row per segment),
    <channel_id>.<segment_id>.npy/.mask.npy/.t.npy, events.parquet,
    labels.parquet, recording.json. Values are stored EXACTLY as released —
    no filtering, resampling or normalisation anywhere (spec §1 L30/L46).

    Not opt-in (review R7): the last three path components
    (participant/session/recording ids) and every channel_id must be opaque
    under LABEL_BEARING_ID_PATTERNS plus caller `forbidden_id_patterns`
    (spec §1 L23), and non-empty event notes are refused unless the event
    carries authored_by == "adapter" (participant-authored text, spec §1 L42)."""
    import json
    import numpy as np
    import pandas as pd
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    id_patterns = [*LABEL_BEARING_ID_PATTERNS,
                   *(str(p) for p in forbidden_id_patterns)]
    assert_ids_opaque(
        [*root.parts[-3:], *(str(c.channel_id) for c in channels)], id_patterns)
    for record in events:  # notes are adapter-authored only (R7; L42)
        text = str(record.notes or "").strip()
        if not text:
            continue
        if record.authored_by != "adapter":
            raise ValueError(
                "event notes refused: non-empty notes require an explicit "
                "authored_by='adapter' declaration (spec §1 L42)")
        if _PARTICIPANT_SPEECH.search(text):
            raise ValueError(
                "event notes refused: text looks like participant-authored/"
                "reported speech or PII (spec §1 L42)")
    forbidden = {str(c) for c in forbidden_text_columns}
    tables = {"channels": [vars(c) for c in channels],
              "events": [vars(e) for e in events],
              "labels": [vars(l) for l in labels]}
    for table, rows in tables.items():  # participant-authored text refused (L42)
        bad = forbidden & {k for row in rows for k in row}
        if bad:
            raise ValueError(f"{table}: participant-authored column(s) {sorted(bad)} refused (L42)")
    assert_segments_disjoint(channels)  # D1: unobserved between segments, never overlapping
    assert_channel_rate_uniform(channels)  # L29: one rate triple per channel (NVM-P001 guard)
    if collapsed := apply_ibi_density_floor(channels):  # D6 floor, library-enforced (v1.0.9)
        meta.decode_steps.append(
            f"library D6 floor (spec v1.0.9): {len(collapsed)} ibi segment(s) below "
            f"{IBI_COLLAPSE_FLOOR_BPS} beats/s set present -> present_collapsed: {', '.join(collapsed)}")
    t_required = {"irregular", "documented≠observed", "export_grid"}  # L35
    for record in channels:
        key = (record.channel_id, record.segment_id)
        if "/" in key[0] or "/" in key[1]:
            raise ValueError("channel_id/segment_id must be filename-safe")
        values, mask = np.asarray(arrays[key]), np.asarray(masks[key])
        if values.shape[0] != record.n_samples or mask.shape[0] != record.n_samples:
            raise ValueError(f"{key}: array/mask length != n_samples")
        if mask.dtype != np.uint8 or set(np.unique(mask).tolist()) - set(MASK_CODE_NAMES):
            raise ValueError(f"{key}: mask must be uint8 with codes 0-6 (L35)")
        t = timestamps.get(key)
        if t is None and (record.rate_status in t_required or record.timestamps_source == "release"):
            raise ValueError(f"{key}: .t.npy mandatory under this rate_status/timestamps_source (L35)")
        stem = root / f"{key[0]}.{key[1]}"
        np.save(f"{stem}.npy", values)
        np.save(f"{stem}.mask.npy", mask)
        if t is not None:
            np.save(f"{stem}.t.npy", np.asarray(t, dtype=np.float64))  # L35: float64 recording clock
    pd.DataFrame(tables["channels"]).to_parquet(root / "channels.parquet", index=False)
    pd.DataFrame(tables["events"]).to_parquet(root / "events.parquet", index=False)
    pd.DataFrame(tables["labels"]).to_parquet(root / "labels.parquet", index=False)
    (root / "recording.json").write_text(
        json.dumps(asdict(meta), indent=2, sort_keys=True), encoding="utf-8")
    return root


def read_recording(root) -> Recording:
    """Inverse of write_recording."""
    import json
    import numpy as np
    import pandas as pd
    root = Path(root)
    meta = RecordingMeta(**json.loads((root / "recording.json").read_text(encoding="utf-8")))
    channel_rows = pd.read_parquet(root / "channels.parquet").to_dict("records")
    for row in channel_rows:  # pyarrow list columns arrive as ndarrays
        row["release_processing"] = list(row["release_processing"])
        row["mask_codes_present"] = [int(c) for c in row["mask_codes_present"]]
    channels = [ChannelRecord(**row) for row in channel_rows]
    arrays, masks, timestamps = {}, {}, {}
    for record in channels:
        key = (record.channel_id, record.segment_id)
        stem = root / f"{key[0]}.{key[1]}"
        arrays[key] = np.load(f"{stem}.npy", allow_pickle=False)
        masks[key] = np.load(f"{stem}.mask.npy", allow_pickle=False)
        t_path = Path(f"{stem}.t.npy")
        if t_path.exists():
            timestamps[key] = np.load(t_path, allow_pickle=False)
    events = [EventRecord(**r) for r in pd.read_parquet(root / "events.parquet").to_dict("records")]
    labels = [LabelRow(**r) for r in pd.read_parquet(root / "labels.parquet").to_dict("records")]
    return Recording(meta, channels, arrays, masks, timestamps, events, labels)
