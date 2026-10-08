"""Label-free view of a harmonized corpus (spec section 7.1).

Every NVM-P0xx preprocessing runner is handed this view, never the full Tier
S store: signals, masks, timestamps; events restricted to the kinds
{session_boundary, sync_offset, artefact_note, marker} with ``label_a``,
``phase_b`` and ``challenge_type`` dropped, and ``marker`` events whose
``leak_risk`` is ``presence_identifies_condition`` dropped entirely (spec
v1.0.8 — HPO-CLD Beep/Confirm markers exist only in High trials); one boolean ``reference_segment``
(true only for phase_b in {anchor_*, baseline*}, computed BEFORE the drop);
no self-report events, no ``labels.parquet``, no outcome_covariates.

``recording.json`` IS copied minus ``raw_files[].path`` (entries keep
``sha256`` only) — binding ruling reports/m3/tiers_RULINGS.md Q4:
``clock_origin``, ``decode_steps``, ``rate_table`` and ``native_tier_status``
are label-free and NVM-P0xx runners need them; original paths may be
label-bearing (UNIVERSE; spec §1 L23), so only hashes pass.
The Sentinel enforces the view by a column allowlist plus the view's manifest
hash (``check_label_free_input``).
"""

from __future__ import annotations

import hashlib
import os
import json
import shutil
from pathlib import Path

import pandas as pd

LABEL_FREE_EVENT_KINDS = frozenset({  # spec section 7.1
    "session_boundary", "sync_offset", "artefact_note", "marker",
})

LABEL_FREE_EVENT_COLUMNS = [  # EventRecord minus label_a/phase_b/challenge_type
    "event_id", "onset_s", "offset_s", "kind", "source",
    "onset_uncertainty_s", "onset_uncertainty_source", "element_index",
    "repetition_index", "anchor_eligible", "leak_risk", "notes",
    "localization", "evidence", "reference_segment",
]

# Column allowlist the Sentinel enforces on a runner's declared input columns.
ALLOWED_COLUMNS = frozenset({
    # channels.parquet: every section-1 column is signal/QC metadata, label-free
    "channel_id", "segment_id", "kind", "source_modality", "device",
    "device_class", "site", "site_status", "tier_kind", "release_processing",
    "rate_documented_hz", "rate_observed_hz", "rate_observed_method",
    "rate_status", "units", "units_status", "dtype", "n_samples",
    "t0_recording_clock_s", "t1_recording_clock_s", "t0_device_clock_s",
    "clock_id", "alignment_status", "channel_state", "timestamps_source",
    "mask_codes_present", "role",
    # opaque directory/paths identity
    "participant_id", "session_id", "recording_id",
    # recording.json keys that survive into the view (ruling Q4); in the
    # view raw_files entries carry sha256 only, never the original path.
    "native_tier_status", "clock_origin", "devices", "rate_table",
    "decode_steps", "session_structure", "adapter_sha", "raw_files",
    *LABEL_FREE_EVENT_COLUMNS,
})

_DROP_EVENT_COLUMNS = ("label_a", "phase_b", "challenge_type")
PRESENCE_IDENTIFIES_CONDITION = "presence_identifies_condition"  # spec v1.0.8 (HPO-CLD Beep/Confirm markers)


def _to_label_free_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Restrict to label-free kinds, add reference_segment, drop label columns."""
    kept = frame[frame["kind"].isin(LABEL_FREE_EVENT_KINDS)].copy() if not frame.empty \
        else frame.iloc[0:0].copy()
    if len(kept) and "leak_risk" in kept.columns:  # spec v1.0.8 §7.1: presence itself identifies the condition
        kept = kept[~((kept["kind"] == "marker") &
                      (kept["leak_risk"] == PRESENCE_IDENTIFIES_CONDITION))].copy()
    phase = kept["phase_b"] if "phase_b" in kept.columns else pd.Series(dtype=object)
    reference = (
        phase.fillna("").astype(str).str.startswith(("anchor_", "baseline"))
        if len(kept) else pd.Series(dtype=bool)
    )
    kept["reference_segment"] = reference
    kept = kept.drop(columns=[c for c in _DROP_EVENT_COLUMNS if c in kept.columns])
    for column in LABEL_FREE_EVENT_COLUMNS:
        if column not in kept.columns:
            kept[column] = None
    return kept[LABEL_FREE_EVENT_COLUMNS]


_HASH_CHUNK = 8 << 20


def _relative_files(root: Path, subdirs=None) -> list[str]:
    """Sorted relative POSIX paths of every regular file under root (or under
    the given first-level subdirs), MANIFEST.json excluded. Walks with
    os.scandir and keeps only strings: the previous Path-object materialisation
    needed ~46 GB for the 14 M-file view (2026-09-21) and OOM-killed a running
    grid. Ordering == sorted(Path) (PurePath orders by its parts tuple),
    so the digest is byte-identical to the pre-2026-09-21 implementation."""
    root = Path(root)
    out: list[str] = []
    stack = [root / d for d in subdirs] if subdirs else [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    elif e.is_file() and e.name != "MANIFEST.json":
                        out.append(os.path.relpath(e.path, root))
        except FileNotFoundError:
            continue
    out.sort(key=lambda rel: rel.split("/"))  # == sorted(Path): PurePath orders by parts
    return out


def _digest_files(root: Path, rel_files: list[str]) -> str:
    digest = hashlib.sha256()
    root = Path(root)
    for rel in rel_files:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        with open(root / rel, "rb") as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _hash_files(root: Path) -> str:
    """Deterministic sha256 over relative paths + bytes (MANIFEST.json excluded)."""
    return _digest_files(root, _relative_files(root))


def build_label_free_view(corpus_root, view_root=None) -> tuple[Path, str]:
    """Build the section-7.1 view of a Tier S corpus store.

    Reads ``<corpus_root>/signals/<pid>/<sid>/<rid>/`` recording dirs (opaque
    ids preserved verbatim), copies ``.npy``/``.mask.npy``/``.t.npy`` and
    ``channels.parquet`` unchanged, writes the restricted ``events.parquet``
    and a ``recording.json`` whose ``raw_files`` entries keep only
    ``sha256`` (ruling Q4), and never copies ``labels.parquet``. Returns
    ``(view_dir, manifest_hash)``; the hash is also recorded in the view's
    ``MANIFEST.json``.
    """
    corpus_root = Path(corpus_root)
    signals_root = corpus_root / "signals"
    if not signals_root.is_dir():
        signals_root = corpus_root
    view_root = Path(view_root) if view_root else \
        corpus_root.with_name(corpus_root.name + ".label_free")
    view_root.mkdir(parents=True, exist_ok=True)
    n_recordings = 0
    n_events_kept = 0
    n_events_dropped = 0
    n_presence_markers_dropped = 0  # spec v1.0.8 §7.1
    for source_dir in sorted(p for p in signals_root.rglob("*") if (p / "channels.parquet").exists()):
        relative = source_dir.relative_to(signals_root)
        target_dir = view_root / "signals" / relative
        target_dir.mkdir(parents=True, exist_ok=True)
        n_recordings += 1
        for artifact in sorted(source_dir.iterdir()):
            if artifact.name == "labels.parquet":
                continue
            if artifact.name == "recording.json":  # ruling Q4: minus raw_files[].path
                meta = json.loads(artifact.read_text(encoding="utf-8"))
                meta["raw_files"] = [
                    {"sha256": entry.get("sha256")}
                    for entry in meta.get("raw_files", [])
                ]
                (target_dir / "recording.json").write_text(
                    json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            elif artifact.name == "events.parquet":
                full = pd.read_parquet(artifact)
                free = _to_label_free_events(full)
                n_events_kept += len(free)
                n_events_dropped += len(full) - len(free)
                if len(full) and "leak_risk" in full.columns:
                    n_presence_markers_dropped += int(((full["kind"] == "marker") &
                                                       (full["leak_risk"] == PRESENCE_IDENTIFIES_CONDITION)).sum())
                free.to_parquet(target_dir / "events.parquet", index=False)
            elif artifact.suffix in {".npy", ".parquet"} or artifact.name.endswith(".mask.npy") \
                    or artifact.name.endswith(".t.npy"):
                shutil.copy2(artifact, target_dir / artifact.name)
    manifest_hash = _hash_files(view_root)
    manifest = {
        "view": "label_free",
        "spec": "HARMONIZATION_SPEC_v1 section 7.1",
        "source_corpus": corpus_root.name,
        "n_recordings": n_recordings,
        "n_events_kept": n_events_kept,
        "n_events_dropped": n_events_dropped,
        "n_presence_markers_dropped": n_presence_markers_dropped,
        "manifest_hash": manifest_hash,
    }
    (view_root / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return view_root, manifest_hash


def view_manifest_hash(view_dir, corpora=None) -> str:
    """Recompute the deterministic hash of an existing view directory. With
    corpora (collection of corpus dir names) the hash covers only those
    corpora's files (paths still relative to the view root, MANIFEST.json
    excluded, same rule as _hash_files) so a --corpora subset run does not
    hash every corpus (~4 min); the run record
    must state which corpora the hash covers (scripts/run_nvm_p001.py
    meta['hash_scope'])."""
    root = Path(view_dir)
    if not corpora:
        return _hash_files(root)
    return _digest_files(root, _relative_files(root, sorted(set(corpora))))


def check_label_free_input(run_manifest: dict, expected_view_manifest_hash: str | None = None) -> None:
    """Sentinel gate (spec section 7.1): raise unless the runner's declared
    input columns are within the allowlist and its consumed view hash matches
    the registered one. A runner importing CanonicalWindow label fields fails
    registration upstream; this check covers columns and view identity."""
    columns = set(run_manifest.get("columns", []))
    outside = sorted(columns - ALLOWED_COLUMNS)
    if outside:
        raise ValueError(
            f"label-free input violation: columns outside the section-7.1 "
            f"allowlist: {outside}")
    if expected_view_manifest_hash is not None and \
            run_manifest.get("view_manifest_hash") != expected_view_manifest_hash:
        raise ValueError("label-free input violation: view manifest hash mismatch")
