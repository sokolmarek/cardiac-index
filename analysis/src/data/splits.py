"""Participant-independent split generation (docs/plans/02 section 12).

Deterministic given a seed: same participant list + seed + ratios always
produces the same assignment, so `controller.hashing.split_hash` is a
reliable identity for "this exact split," not just "some split."
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def participant_independent_split(
    participant_ids: list[str],
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    allow_empty: bool = False,
    group_ids: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return {participant_id: "train"|"val"|"test"}.

    Never splits by window/session -- every window belonging to a
    participant goes to that participant's assigned group (AGENTS.md rule
    3: never create splits by shuffling windows within a participant
    across groups).

    M10 fix: with a small participant count and/or lopsided ratios,
    rounding can produce an empty group (e.g. an empty test set), which
    previously failed silently -- downstream code would "evaluate" on
    zero participants and look like a completed run rather than a broken
    split. Raises unless the caller explicitly opts in via allow_empty.
    """
    if group_ids is not None:  # group-aware path (spec section 6, D8)
        return group_aware_split(
            {str(pid): str(group_ids.get(pid, pid)) for pid in participant_ids},
            seed, ratios, allow_empty,
        )
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    ids = sorted(set(participant_ids))  # sort first: order-independent input, deterministic output
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)

    assignment: dict[str, str] = {}
    for pid in shuffled[:n_train]:
        assignment[pid] = "train"
    for pid in shuffled[n_train:n_train + n_val]:
        assignment[pid] = "val"
    for pid in shuffled[n_train + n_val:]:
        assignment[pid] = "test"

    if not allow_empty:
        counts = {"train": 0, "val": 0, "test": 0}
        for group in assignment.values():
            counts[group] += 1
        empty_groups = [g for g, c in counts.items() if c == 0]
        if empty_groups:
            raise ValueError(
                f"participant-independent split produced empty group(s) {empty_groups} "
                f"from {n} participants with ratios {ratios} -- pass allow_empty=True "
                "only if this is genuinely intended."
            )
    return assignment


def group_aware_split(
    memberships: dict[str, str],
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    allow_empty: bool = False,
) -> dict[str, str]:
    """Group-atomic participant split (spec section 6, D8).

    Every participant carries a ``group_id`` (dyad, repeated sessions, shared
    device, cross-corpus person -- KB section 8) and a group is never split
    across folds. Deterministic: group ids are sorted, shuffled with the
    seed, then greedily assigned to the first fold still under its
    participant-count quota (a large group may therefore overshoot a quota
    rather than ever be divided; ratios are targets, not guarantees).
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")
    members: dict[str, list[str]] = {}
    for pid, gid in memberships.items():
        members.setdefault(str(gid), []).append(str(pid))
    group_ids = sorted(members)
    random.Random(seed).shuffle(group_ids)
    n = len(memberships)
    n_train = min(round(n * ratios[0]), n)
    n_val = min(round(n * ratios[1]), n - n_train)
    assignment: dict[str, str] = {}
    n_train_done = 0
    n_val_done = 0
    for gid in group_ids:
        fold = "train" if n_train_done < n_train else \
               "val" if n_val_done < n_val else "test"
        for pid in members[gid]:
            assignment[pid] = fold
        if fold == "train":
            n_train_done += len(members[gid])
        elif fold == "val":
            n_val_done += len(members[gid])
    if not allow_empty:
        counts = {fold: list(assignment.values()).count(fold) for fold in ("train", "val", "test")}
        empty = [fold for fold, c in counts.items() if c == 0]
        if empty:
            raise ValueError(
                f"group-aware split produced empty group(s) {empty} from {n} "
                f"participants in {len(members)} groups with ratios {ratios} -- "
                "pass allow_empty=True only if this is genuinely intended."
            )
    return assignment


def check_monotone_version(previous: dict[str, str] | None, new: dict[str, str]) -> None:
    """Spec section 6 monotone versioning: ``_v<k+1>`` may add participants or
    groups but never moves a participant already assigned to ``test`` out of
    it — test->train AND test->val are both refused (binding ruling
    reports/m3/tiers_RULINGS.md "PLAN Q2-Q6": a test participant never
    leaves test)."""
    if not previous:
        return
    moved = sorted(pid for pid, fold in previous.items()
                   if fold == "test" and new.get(pid) in {"train", "val"})
    if moved:
        raise ValueError(
            f"monotone split versioning violated: {len(moved)} participant(s) "
            f"moved test -> train/val (a test participant never leaves test): {moved}"
        )


def write_split_manifest(
    directory,
    corpus: str,
    version: int,
    assignment: dict[str, str],
    group_ids: dict[str, str],
    seed: int,
    strata: dict | None = None,
) -> Path:
    """Write ``<directory>/<corpus>_v<k>.json`` (spec section 6):
    participant -> fold with group_id and seed; ``strata`` are balance checks
    reported per fold, never fold keys, and per-corpus manifests contain no
    holdout partition. The monotone check runs against ``_v<k-1>`` if present."""
    if version < 1:
        raise ValueError("version must be >= 1")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    previous_path = directory / f"{corpus}_v{version - 1}.json"
    if version > 1 and previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        check_monotone_version(previous.get("assignment", {}), assignment)
    payload = {
        "corpus": corpus,
        "version": version,
        "seed": seed,
        "assignment": dict(sorted(assignment.items())),
        "group_ids": {pid: str(group_ids.get(pid, pid)) for pid in sorted(assignment)},
        "strata": strata or {},
        "final_holdout_partition": None,
    }
    path = directory / f"{corpus}_v{version}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_suite_manifest(
    path,
    version: int,
    folds: dict,
    stimulus_overlaps: dict,
    published_test_set_status: dict,
    final_holdout_corpora: list | tuple = (),
    cross_corpus_person_groups: dict | None = None,
    registry_designated: set | frozenset | None = None,
) -> Path:
    """Write ``SUITE_v<k>.json`` (spec section 6): declares leave-one-corpus-out
    and leave-one-paradigm-family-out folds plus ``stimulus_overlaps`` and
    ``published_test_set_status`` so folds are not silently contaminated.

    ``final_holdout_corpora`` MIRRORS an existing designation; it can never
    create one. Designation is corpus-level, is made only by
    ``registry.mark_final_holdout`` under an explicit human decision (HD-001,
    resolved per corpus by HD-013), and this manifest is downstream of it. A
    non-empty list is therefore accepted only when the caller supplies
    ``registry_designated`` -- the set the registry actually holds -- and every
    named corpus is in it. (Before 2026-09-22 any non-empty list simply raised,
    which made the suite unable to record a designation at all once one existed;
    the fix keeps the *authority* in the registry while letting the manifest
    state what the folds must respect.)"""
    final_holdout_corpora = sorted(final_holdout_corpora or ())
    if final_holdout_corpora:
        if registry_designated is None:
            raise ValueError(
                "final_holdout_corpora is non-empty but registry_designated was not supplied: "
                "a suite manifest may only MIRROR registry.mark_final_holdout (HD-001), never designate")
        undesignated = [c for c in final_holdout_corpora if c not in set(registry_designated)]
        if undesignated:
            raise ValueError(
                f"corpora {undesignated} are not FINAL_HOLDOUT in the registry; designate them with "
                "registry.mark_final_holdout(<corpus>, actor='human') under a resolved human decision first")
    payload = {
        "version": version,
        "folds": folds,
        "stimulus_overlaps": stimulus_overlaps,
        "published_test_set_status": published_test_set_status,
        "final_holdout_corpora": final_holdout_corpora,
        # D8: cross-corpus person groups (CLARE<->CL-Drive shared ids) declared here so
        # leave-one-corpus-out folds are not silently contaminated; {} until such corpora are adapted
        "cross_corpus_person_groups": dict(cross_corpus_person_groups or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
