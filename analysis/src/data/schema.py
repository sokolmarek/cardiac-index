"""Canonical dataset schema (docs/plans/02 section 2).

`CanonicalWindow` is the unit stored in a dataset's canonical parquet
table: one fixed-length time window of one recording, carrying enough
provenance to trace it back to raw data and enough structure that a
Sentinel/split routine never needs to touch raw signal to reason about
leakage. Only the fields that a real adapter can currently populate are
required; everything else stays `None`/empty rather than invented.

Two label layers (docs/plans/02 section 3) are preserved explicitly:
`condition_original` (the dataset's own label) and `phase` (this
project's harmonized ontology position -- baseline/challenge/recovery/etc).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

from src.data.tier_s import (
    ALIGNMENT_OFFSET_PREFIX,
    ALIGNMENT_STATUS,
    SITES as KNOWN_SITES,
)

SCHEMA_VERSION = 2  # docs/HARMONIZATION_SPEC_v1.md §2

# Harmonized phase ontology (docs/plans/02 section 3, condensed for bootstrap).
# Adapters map dataset-native condition labels onto these; the *original*
# label is always preserved separately in `condition_original`.
KNOWN_PHASES = {
    # Label-free initial-reference windows emitted by adapters with an
    # explicit pre-perturbation anchor API (for example VitaStress).
    "anchor_initial_baseline",
    "baseline",
    "challenge",
    "recovery",
    "anticipation",
    "adaptation",
    "transient",
    "ignore",
    "unknown",
    # WAUC's synchronized marker stream distinguishes the two baseline
    # regimes and the intervening task-setup interval.  Keeping these names
    # prevents the physically active baseline from being collapsed into rest.
    "baseline_standstill",
    "baseline_movement_only",
    "task_setup_transition",
    "task",
    "practice",
    "anchor_standstill",
    "anchor_movement_only",
    "inter_session_unmarked",
}

KNOWN_PARADIGM_FAMILIES = {
    "cognitive",
    "psychological_stress",
    "affective",
    "physical",
    "recovery_rest",
    "mixed",
    # M1 red-team remediation (MJ10): ADABASE's baseline LEVEL 2/3 (passive
    # visual/driving stimulus, no task) is documented as NOT equivalent to
    # true blank-screen rest -- see src/data/adapters/adabase.py's
    # _classify_condition. Distinct from "recovery_rest" so that
    # distinction survives into the canonical schema instead of being
    # silently collapsed.
    "passive_stimulus_baseline",
}

# Documented vocabulary for `CanonicalWindow.physical_activation_category`
# (schema hygiene split, 2026-09-14; see that field's docstring below).
KNOWN_PHYSICAL_ACTIVATION_CATEGORIES = {
    "rest",
    "seated_task",
    "speaking",
    "treadmill",
    "cycling",
    "unknown",
}

# --- schema_version 2 (spec §2 L50): one column class per column ----------
KNOWN_COLUMN_CLASSES = frozenset({
    "identity", "signal_input", "quality", "time_position", "context_u",
    "layer_a", "layer_b", "outcome_covariate",
})

COLUMN_CLASSES = {
    "dataset_id": "identity", "participant_id": "identity",
    "session_id": "identity", "recording_id": "identity",
    "experiment_name": "identity", "task_name": "identity",
    "block_family": "identity", "paradigm_family": "identity",
    "preproc_config_id": "identity", "window_grid": "identity",
    # tier_w.py provenance dict columns (per-feature detector/version); not
    # CanonicalWindow fields, but they land in the same parquet table.
    "detector": "identity", "detector_version": "identity",
    "features": "signal_input",
    "modalities_available": "quality", "modality_quality_flags": "quality",
    "sampling_rates": "quality", "qc_flags": "quality",
    "n_valid_fraction": "quality", "quality_value": "quality",
    "alignment_status": "quality",
    # L50: time_position = all elapsed/position/order fields (the ADABASE
    # window_index AUC 1.0 lesson); channel_set_id is explicitly grouped here
    # as a stratification key, never a default input.
    "window_index": "time_position", "window_start_s": "time_position",
    "window_end_s": "time_position", "recording_clock_start_s": "time_position",
    "relative_time_from_phase_onset_s": "time_position",
    "condition_position_in_protocol": "time_position",
    "within_study_elapsed_s": "time_position", "stimulus_position": "time_position",
    "protocol_order": "time_position", "protocol_version": "time_position",
    "study_order": "time_position", "stimulus_order": "time_position",
    "preceding_stimulus": "time_position", "channel_set_id": "time_position",
    # context_u: assigned condition over an interval — the only Layer B
    # fields admissible as default R-COND input (L50). Binding ruling
    # reports/m3/tiers_RULINGS.md Q2: context_u = {challenge_type,
    # challenge_intensity_ordinal} (the assigned elicitor and its
    # within-dataset intensity). `phase` stays layer_b: it encodes protocol
    # position and is a registered arm, never a default input.
    "challenge_type": "context_u", "challenge_intensity_ordinal": "context_u",
    # Layer A = verbatim as shipped (D5 L15).
    "condition_original": "layer_a", "challenge_intensity_original": "layer_a",
    "affective_valence": "layer_a", "affective_arousal": "layer_a",
    "subjective_workload": "layer_a", "subjective_stress": "layer_a",
    # Layer B = harmonized (D5 L15).
    "phase": "layer_b",
    "physical_activation": "layer_b", "physical_activation_category": "layer_b",
    "social_evaluative_component": "layer_b", "cognitive_demand": "layer_b",
    "performance_accuracy": "outcome_covariate",
    "reaction_time_s": "outcome_covariate",
    "outcome_covariates": "outcome_covariate",
}


def column_class(name: str) -> str:
    """Return the spec §2 L50 column class for a CanonicalWindow column;
    loaders request columns by class, never by ad-hoc name lists."""
    try:
        return COLUMN_CLASSES[name]
    except KeyError:
        raise KeyError(f"column '{name}' has no registered column class (spec §2 L50)") from None


# spec §5 L64 -> synthesis Table 1.A (docs/HARMONIZATION_SPEC_v1_KB_SYNTHESIS.md
# L11-39): 23 KB-sourced classes + finger_cuff_nibp + smartwatch_multisensor
# (added by the v1 freeze itself) + "other" = 26 values — binding ruling
# reports/m3/tiers_RULINGS.md Q1 (the DRAFT 2a "24" was a stale count;
# v1 says 25 + other).
KNOWN_DEVICE_CLASSES = frozenset({
    "chest_ecg_research", "limb_ecg_research", "wrist_ppg_e4", "finger_ppg",
    "earlobe_ppg", "wrist_ppg_medical_watch", "wrist_ppg_consumer_watch",
    "band_derived_1hz", "chest_strap_derived", "chest_resp_belt",
    "eda_wrist_4hz_e4", "eda_research_fingers", "chest_eda_research",
    "bioimpedance_eda_proxy", "chest_acc", "wrist_acc",
    "acc_integrated_caveated", "skt_body", "emg_research",
    "eeg_consumer_headset", "eeg_research_wireless", "gaze_tracker",
    "eeg_research_wired",  # v1.0.11: BioSemi ActiveTwo wired research amplifier (DEAP Q1)
    "facial_video_derived", "finger_cuff_nibp", "smartwatch_multisensor",
    "ppg_wired_research",  # v1.0.7: BITalino (r)evolution wired PPG (HPO-CLD), placement per site
    "other",
})

KNOWN_PROTOCOL_ORDER = frozenset({  # spec §5 L64
    "counterbalanced_documented", "counterbalanced_observed", "fixed", "not_stated",
})

KNOWN_WINDOW_GRIDS = frozenset({"phase_aligned", "session_grid"})  # spec §2 L50


def physical_activation_bool_from_category(category: str | None) -> bool | None:
    """The one documented rule deriving the plain-bool `physical_activation`
    field from the richer `physical_activation_category` vocabulary.

    `treadmill` and `cycling` are real physical exertion/movement -> True.
    `speaking` also maps to True: sustained vocalization is itself a
    physical/respiratory confound, not a cognitively-pure condition -- this
    is the WDDFIS decoding audit's own movement-confound finding, which
    applies to four of five STRESS blocks there (reports/dataset_audits/
    WDDFIS.md section 4a). `rest` and `seated_task` involve no physical
    exertion -> False. `unknown` (and `None`) stays `None`: "unknown must
    remain unknown" (M1 section 4), never guessed.
    """
    if category is None or category == "unknown":
        return None
    if category not in KNOWN_PHYSICAL_ACTIVATION_CATEGORIES:
        raise ValueError(
            f"physical_activation_category '{category}' not in KNOWN_PHYSICAL_ACTIVATION_CATEGORIES"
        )
    return category in {"treadmill", "cycling", "speaking"}


@dataclass
class CanonicalWindow:
    dataset_id: str
    participant_id: str
    session_id: str
    recording_id: str

    window_index: int
    window_start_s: float
    window_end_s: float

    paradigm_family: str | None = None
    condition_original: str | None = None  # Layer A: dataset's own label, verbatim
    phase: str = "unknown"  # Layer B: harmonized ontology position
    block_family: str | None = None  # dataset-adapter structural family; distinct from paradigm/construct labels

    # --- Hierarchical challenge ontology (M1 milestone, plan 02 section 3) ---
    # Deliberately separate axes, never collapsed into one "stress"/"load"
    # scalar (AGENTS.md scientific rule 1: do not equate task difficulty,
    # subjective workload, stress and arousal). Each stays None/unknown
    # unless a specific adapter has real, verified grounds to populate it --
    # "unknown must remain unknown" (M1 section 4), never inferred from a
    # dataset's name or paradigm_family alone.
    challenge_type: str | None = None  # dataset-specific descriptor, e.g. "n_back", "tsst", "driving"
    challenge_intensity_original: str | None = None  # dataset's own level label, verbatim (Layer A for intensity)
    challenge_intensity_ordinal: int | None = None  # harmonized 0..N ordinal within THIS dataset's own graded levels only -- never compared numerically across datasets without explicit renormalization
    # Schema hygiene split (2026-09-14): this field was widened to
    # `bool | str | None` when the VitaStress adapter needed a categorical
    # vocabulary richer than a boolean, and WDDFIS then added "cycling" to
    # that vocabulary. A mixed-type field is a footgun for downstream
    # forecasting code, so the two concerns are now separate fields.
    # `physical_activation` stays a plain bool for every adapter: does this
    # condition involve real physical exertion/movement? Legacy adapters
    # (wesad, adabase, affectiveroad, hpocld, wauc) populate only this one.
    physical_activation: bool | None = None
    # Protocol-rich adapters (vitastress, wddfis) additionally populate this
    # with the documented categorical vocabulary -- rest/seated_task/
    # speaking/treadmill/cycling/unknown (KNOWN_PHYSICAL_ACTIVATION_CATEGORIES
    # above) -- so speech and sustained exertion remain distinguishable
    # first-class covariates rather than being collapsed to one boolean.
    # `physical_activation_bool_from_category` is the single rule those two
    # adapters use to derive `physical_activation` above from this value.
    physical_activation_category: str | None = None
    social_evaluative_component: bool | None = None  # e.g. TSST-style social judgment/public-speaking component present?
    cognitive_demand: bool | None = None  # does this condition impose a cognitive workload task (n-back, driving attention, etc.)?
    affective_valence: float | None = None  # dataset-provided continuous/ordinal valence rating, verbatim scale (document scale in adapter docstring)
    affective_arousal: float | None = None  # dataset-provided continuous/ordinal arousal rating, verbatim scale

    # --- Subjective / behavioral covariates (plan 02 section 2) ---
    subjective_workload: float | None = None  # e.g. NASA-TLX overall/subscale, verbatim scale
    subjective_stress: float | None = None  # dataset's own subjective stress rating/metric, verbatim scale
    performance_accuracy: float | None = None
    reaction_time_s: float | None = None

    # FRQ-09 spot-check correction (2026-09-14; reports/reviews/
    # dataset audit spot check, cross-cutting
    # checks): `features` is the physiological-input container that
    # downstream forecasting code treats as an input-allowlist candidate.
    # A post-trial subjective rating or performance-derived score must
    # never sit there. The named scalar covariates above
    # (subjective_workload/subjective_stress/performance_accuracy/
    # reaction_time_s) cover the common cases; this dict is for adapter-
    # specific outcome/label-like quantities that do not fit any of those
    # -- e.g. HPO-CLD's `reweighted_tlx` (the paper's own normalised
    # [0,1] workload label, Eq. 2 -- a differently-scaled quantity from
    # the raw `subjective_workload` TLX score, so it is kept separate
    # rather than overwriting that field) and `crr` (which HPO-CLD's own
    # documentation calls "rating/task agreement, NOT performance
    # accuracy", so it must not be conflated with `performance_accuracy`
    # either). Never read this as a model-input allowlist; adapters
    # populate it ad hoc, verbatim, with no scale harmonization implied.
    # Ruling 2026-09-15 (MAUS adapter acceptance
    # REQUIRED 1): participant-level trait covariates that have no
    # window-level meaning (e.g. MAUS PSQI) MAY be carried here repeated
    # on every window of that participant -- this dict is a non-input
    # container, so a per-participant constant creates no leakage path;
    # the adapter must name them with a `participant_` prefix or state
    # the participant-level scope in its docstring.
    outcome_covariates: dict[str, float] = field(default_factory=dict)

    # --- Provenance for dynamics preservation (M1 section 6) ---
    experiment_name: str | None = None  # e.g. "n-back", "k-drive", "TSST" -- the named sub-protocol/study
    task_name: str | None = None
    relative_time_from_phase_onset_s: float | None = None  # this window's start, relative to its phase's own onset -- lets a future model use "how far into the challenge are we" without re-deriving it from raw event boundaries
    protocol_order: str | None = None  # dataset-provided within-session block sequence, preserved verbatim
    protocol_version: str | None = None  # dataset-defined/derived counterbalancing version
    condition_position_in_protocol: int | None = None  # one-based ordinal of this condition in protocol_order
    within_study_elapsed_s: float | None = None  # window start relative to the first raw row of this study
    study_order: str | None = None  # adapter-derived counterbalancing order when the raw study onsets establish it
    stimulus_position: int | None = None  # one-based order among the protocol's primary stimuli, before QC
    stimulus_order: str | None = None  # named counterbalancing group, e.g. tsst_first/amusement_first
    preceding_stimulus: str | None = None  # nearest prior primary stimulus for recovery/meditation blocks

    modalities_available: list[str] = field(default_factory=list)
    # modality -> "measured"|"unreliable"|"missing" (M1 red-team remediation,
    # MINOR: this previously said "low_quality", which none of the three
    # CORE adapters ever emitted -- they use "unreliable", now corrected
    # here to match. "missing" is a legitimate value for a future adapter
    # whose device can genuinely drop a channel mid-recording; none of
    # WESAD/ADABASE/AffectiveROAD's fixed per-window channel sets can be
    # truly absent, so none of their adapters emits it today -- that is
    # not a bug to fix in those three, just a value this vocabulary
    # reserves for datasets that actually need it.
    modality_quality_flags: dict[str, str] = field(default_factory=dict)
    sampling_rates: dict[str, float] = field(default_factory=dict)  # modality -> Hz

    features: dict[str, float] = field(default_factory=dict)  # handcrafted feature name -> value
    qc_flags: list[str] = field(default_factory=list)

    # --- schema_version 2 additions (spec §2 L50) ---------------------------
    preproc_config_id: str = "bootstrap-0"  # L52: interim config until NVM-P0xx freezes one
    window_grid: str = "session_grid"  # KNOWN_WINDOW_GRIDS
    n_valid_fraction: dict[str, float] = field(default_factory=dict)  # per channel; mask-code-0 fraction
    quality_value: dict[str, float] = field(default_factory=dict)  # per channel; continuous
    recording_clock_start_s: float | None = None  # once per row; per-channel indices derived
    channel_set_id: str | None = None  # hash of the sorted available-channel list
    alignment_status: dict[str, str] = field(default_factory=dict)  # per channel (spec §1 L31)

    def __post_init__(self) -> None:
        if self.phase not in KNOWN_PHASES:
            raise ValueError(f"phase '{self.phase}' not in KNOWN_PHASES {KNOWN_PHASES}")
        if self.paradigm_family is not None and self.paradigm_family not in KNOWN_PARADIGM_FAMILIES:
            raise ValueError(f"paradigm_family '{self.paradigm_family}' not in KNOWN_PARADIGM_FAMILIES")
        if (
            self.physical_activation_category is not None
            and self.physical_activation_category not in KNOWN_PHYSICAL_ACTIVATION_CATEGORIES
        ):
            raise ValueError(
                f"physical_activation_category '{self.physical_activation_category}' "
                f"not in KNOWN_PHYSICAL_ACTIVATION_CATEGORIES"
            )
        if self.window_grid not in KNOWN_WINDOW_GRIDS:
            raise ValueError(f"window_grid '{self.window_grid}' not in KNOWN_WINDOW_GRIDS")
        bad_alignment = {
            v for v in self.alignment_status.values()
            if v not in ALIGNMENT_STATUS and not v.startswith(ALIGNMENT_OFFSET_PREFIX)
        }
        if bad_alignment:  # spec §1 L31
            raise ValueError(f"alignment_status values {sorted(bad_alignment)} invalid")
        bad_fraction = [k for k, v in self.n_valid_fraction.items() if not 0.0 <= v <= 1.0]
        if bad_fraction:  # a fraction of mask-code-0 samples lives in [0,1]; NaN fails too
            raise ValueError(f"n_valid_fraction outside [0,1] for channels {bad_fraction}")

    def to_row(self) -> dict:
        d = asdict(self)
        # Flatten nested dict/list fields to JSON-serializable strings for a
        # tabular (parquet) sink; kept as plain python here so callers choose
        # the sink format.
        return d
