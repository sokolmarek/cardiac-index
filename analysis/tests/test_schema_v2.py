"""schema v2 tests (tiers_PLAN.md "Tests"; review R8/R3/R2): column_class()
lookup, COLUMN_CLASSES covers every CanonicalWindow field, context_u matches
binding ruling Q2, device-class vocabulary matches binding ruling Q1."""

import dataclasses

import pytest

from src.data import tier_s
from src.data.schema import (
    COLUMN_CLASSES,
    KNOWN_COLUMN_CLASSES,
    KNOWN_DEVICE_CLASSES,
    KNOWN_PROTOCOL_ORDER,
    KNOWN_SITES,
    CanonicalWindow,
    column_class,
)


def test_column_classes_cover_every_canonical_window_field():
    fields = {f.name for f in dataclasses.fields(CanonicalWindow)}
    output_only = {"detector", "detector_version"}  # tier_w.py row-dict provenance columns (schema.py note)
    assert set(COLUMN_CLASSES) == fields | output_only  # bijective: no orphans either way
    assert set(COLUMN_CLASSES.values()) <= KNOWN_COLUMN_CLASSES
    for name in fields:
        assert column_class(name) == COLUMN_CLASSES[name]
    with pytest.raises(KeyError, match="column class"):
        column_class("not_a_real_column")


def test_context_u_matches_ruling_q2():
    context_u = {name for name, cls in COLUMN_CLASSES.items() if cls == "context_u"}
    assert context_u == {"challenge_type", "challenge_intensity_ordinal"}
    # ruling Q2: `phase` stays layer_b — a registered arm, never a default input
    assert column_class("phase") == "layer_b"
    assert column_class("challenge_intensity_original") == "layer_a"  # verbatim


def test_device_class_vocabulary_matches_ruling_q1():
    assert len(KNOWN_DEVICE_CLASSES) == 28  # 23 synthesis + 2 freeze + ppg_wired_research (v1.0.7) + eeg_research_wired (v1.0.11) + other
    assert "ppg_wired_research" in KNOWN_DEVICE_CLASSES
    assert {"finger_cuff_nibp", "smartwatch_multisensor", "other"} <= KNOWN_DEVICE_CLASSES


def test_sites_and_protocol_order_vocabularies():
    assert KNOWN_SITES == tier_s.SITES  # schema re-export (tiers_PLAN.md L32)
    assert "wrist_nd" in KNOWN_SITES and "finger" in KNOWN_SITES
    assert KNOWN_PROTOCOL_ORDER == {
        "counterbalanced_documented", "counterbalanced_observed",
        "fixed", "not_stated",
    }  # spec §5 L64
