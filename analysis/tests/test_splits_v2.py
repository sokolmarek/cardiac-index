"""splits schema-v2: group-aware split, monotone versioning, manifest writers
(spec section 6)."""

import json

import pytest

from src.data.splits import (
    check_monotone_version,
    group_aware_split,
    participant_independent_split,
    write_split_manifest,
    write_suite_manifest,
)

MEMBERSHIPS = {
    "p1": "dyad1", "p2": "dyad1",
    "p3": "dyad2", "p4": "dyad2",
    "p5": "g3", "p6": "g4", "p7": "g5", "p8": "g6", "p9": "g7", "p10": "g8",
}


def test_group_aware_split_atomic_and_deterministic():
    a = group_aware_split(MEMBERSHIPS, seed=7)
    assert a == group_aware_split(dict(reversed(list(MEMBERSHIPS.items()))), seed=7)
    assert a["p1"] == a["p2"] and a["p3"] == a["p4"]  # a group is never divided
    assert {"train", "val", "test"} <= set(a.values())
    assert a == group_aware_split(MEMBERSHIPS, seed=7)  # byte-stable across calls


def test_group_aware_split_empty_fold_refusal_and_legacy_kwarg():
    with pytest.raises(ValueError, match="empty group"):
        group_aware_split({"p1": "g1", "p2": "g2"}, seed=1)
    assert group_aware_split({"p1": "g1", "p2": "g2"}, seed=1, allow_empty=True)
    via_wrapper = participant_independent_split(
        list(MEMBERSHIPS), seed=7, group_ids=MEMBERSHIPS)
    assert via_wrapper == group_aware_split(MEMBERSHIPS, seed=7)
    legacy = participant_independent_split(["a", "b", "c", "d", "e"], seed=3)
    assert set(legacy) == {"a", "b", "c", "d", "e"}  # legacy path untouched


def test_monotone_version_check():
    previous = {"p1": "test", "p2": "train"}
    check_monotone_version(previous, {"p1": "test", "p2": "test", "p3": "train"})
    check_monotone_version(None, {"p1": "train"})
    with pytest.raises(ValueError, match="test -> train"):
        check_monotone_version(previous, {"p1": "train", "p2": "train"})
    # ruling "PLAN Q2-Q6": test->val is refused too — a test participant
    # never leaves test.
    with pytest.raises(ValueError, match="never leaves test"):
        check_monotone_version(previous, {"p1": "val", "p2": "train"})


def test_write_split_manifest_and_monotone_refusal(tmp_path):
    assignment = {"p1": "train", "p2": "test"}
    groups = {"p1": "g1", "p2": "g2"}
    path = write_split_manifest(tmp_path, "ACME", 1, assignment, groups, seed=1)
    assert path.name == "ACME_v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["assignment"] == assignment and payload["group_ids"] == groups
    assert payload["seed"] == 1 and payload["final_holdout_partition"] is None
    moved = dict(assignment, p2="train")
    with pytest.raises(ValueError, match="monotone"):
        write_split_manifest(tmp_path, "ACME", 2, moved, groups, seed=1)
    moved_to_val = dict(assignment, p2="val")  # test->val refused too (ruling)
    with pytest.raises(ValueError, match="monotone"):
        write_split_manifest(tmp_path, "ACME", 2, moved_to_val, groups, seed=1)
    grown = dict(assignment, p3="train")
    ok = write_split_manifest(tmp_path, "ACME", 2, grown,
                              dict(groups, p3="g3"), seed=1, strata={"site": {"a": 2}})
    assert ok.name == "ACME_v2.json"
    assert json.loads(ok.read_text(encoding="utf-8"))["strata"] == {"site": {"a": 2}}


def test_write_suite_manifest(tmp_path):
    out = write_suite_manifest(
        tmp_path / "SUITE_v1.json", version=1,
        folds={"leave_one_corpus_out": ["WESAD", "ADABASE"]},
        stimulus_overlaps={"DECAF": "DEAP 40 music clips"},
        published_test_set_status={"HPO-CLD": "released_100_is_authors_test_set"})
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["final_holdout_corpora"] == []
    assert payload["stimulus_overlaps"]["DECAF"].startswith("DEAP")
    with pytest.raises(ValueError, match="final_holdout_corpora"):
        write_suite_manifest(tmp_path / "SUITE_v2.json", 2, {}, {}, {},
                             final_holdout_corpora=["TILES-2018"])
