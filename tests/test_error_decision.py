"""Comprehensive tests for pure-stdlib calibrated error decision model."""

from __future__ import annotations

import ast
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from courtside.tenniserror_schema import MeasuredValue
from courtside.tracking.error_decision import (
    DEFAULT_FEATURE_NAMES,
    DEFAULT_MODEL_VERSION,
    MODEL_SCHEMA_VERSION,
    DecisionModelConfig,
    DecisionReasonCode,
    ErrorCandidate,
    ErrorDecision,
    ErrorEvidence,
    compute_brier_score,
    compute_nll,
    decide_errors,
    default_decision_model,
    extract_error_evidence,
    fit_logistic_weights,
    generate_error_candidates,
    score_error_probability,
    verify_error_candidate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "courtside" / "tracking" / "error_decision.py"
FORBIDDEN_IMPORTS = ("numpy", "scipy", "sklearn", "cv2", "torch", "ultralytics")


def _cand(
    cid: str = "c1",
    *,
    source: str = "tracking_bounce",
    t_event_s: float = 2.0,
    proposed_result: str = "unknown",
    provenance: list[str] | None = None,
    frame_idx: int | None = 60,
    error_id: str | None = None,
) -> ErrorCandidate:
    return ErrorCandidate(
        candidate_id=cid,
        source=source,
        t_event_s=t_event_s,
        frame_idx=frame_idx,
        proposed_result=proposed_result,
        provenance=provenance if provenance is not None else [source],
        error_id=error_id,
    )


def _ev_bounce_out(result: str = "long", *, margin_m: float = 0.45, unc_m: float = 0.20, **kw) -> ErrorEvidence:
    base = dict(
        observed_frames=12,
        observed_coverage=0.92,
        max_occluded_gap=0,
        ball_confidence_min=0.72,
        ball_confidence_mean=0.88,
        ball_occluded_at_event=False,
        contact_refined=True,
        has_bounce_coords=True,
        homography_score=0.92,
        line_support_score=0.78,
        drift_ok=True,
        target_half_known=True,
        bounce_on_target_half=True,
        signed_clearance_m=-abs(margin_m),
        abs_clearance_m=abs(margin_m),
        uncertainty_m=unc_m,
        bounce_result_hint=result,
    )
    base.update(kw)
    return ErrorEvidence(**base)


def _ev_net_error(**kw) -> ErrorEvidence:
    base = dict(
        observed_frames=12,
        observed_coverage=0.92,
        max_occluded_gap=0,
        ball_confidence_min=0.70,
        ball_confidence_mean=0.86,
        ball_occluded_at_event=False,
        contact_refined=True,
        homography_score=0.90,
        line_support_score=0.72,
        drift_ok=True,
        is_net_event=True,
        in_net_band=True,
        speed_drop_ratio=0.35,
        downward_deflection=True,
        horiz_brake_or_reversal=True,
        post_net_drop_frames=3,
    )
    base.update(kw)
    return ErrorEvidence(**base)


def _ev_bounce_in(*, clearance_m: float = 0.90, unc_m: float = 0.20, **kw) -> ErrorEvidence:
    base = dict(
        observed_frames=12,
        observed_coverage=0.92,
        max_occluded_gap=0,
        ball_confidence_min=0.75,
        ball_confidence_mean=0.90,
        ball_occluded_at_event=False,
        has_bounce_coords=True,
        homography_score=0.92,
        line_support_score=0.80,
        drift_ok=True,
        target_half_known=True,
        bounce_on_target_half=True,
        signed_clearance_m=abs(clearance_m),
        abs_clearance_m=abs(clearance_m),
        uncertainty_m=unc_m,
        bounce_result_hint="in",
    )
    base.update(kw)
    return ErrorEvidence(**base)


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import guard
# ---------------------------------------------------------------------------


def test_pure_stdlib_subprocess_import_guard():
    """Loading error_decision.py directly must NOT import any heavy CV/ML library."""
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('ed_isolated', {str(MODULE_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['ed_isolated'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        f"forbidden = {FORBIDDEN_IMPORTS!r}\n"
        "loaded = [name for name in sys.modules if name.split('.')[0] in forbidden]\n"
        "assert not loaded, f'Forbidden imports loaded: {loaded}'\n"
        "cfg = mod.default_decision_model()\n"
        "assert cfg.validate().schema_version == 'error_decision.v1'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_pure_stdlib_ast_imports():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & set(FORBIDDEN_IMPORTS)), f"Found forbidden imports: {imported & set(FORBIDDEN_IMPORTS)}"


# ---------------------------------------------------------------------------
# 2. False-positive suppression
# ---------------------------------------------------------------------------


def test_suppress_rally_continuation_bounce_and_net_rollover():
    # Bounce that looked out or ambiguous, but rally continued with >= 3 frames
    dec_bounce = verify_error_candidate(
        _cand("fp_rally_bounce"),
        _ev_bounce_out("long", rally_continued=True, rally_continuation_frames=5),
    )
    assert dec_bounce.decision == "rejected_non_error"
    assert dec_bounce.result is None
    assert dec_bounce.primary_reason == DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT

    # Net rollover where ball crossed back / opponent hit post-event stroke
    dec_net = verify_error_candidate(
        _cand("fp_net_rollover", source="tracking_net", proposed_result="net"),
        _ev_net_error(net_crossed_back=True, post_event_stroke_detected=True, rally_continuation_frames=4),
    )
    assert dec_net.decision == "rejected_non_error"
    assert dec_net.result is None
    assert dec_net.primary_reason == DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT

    # High-confidence VLM still CANNOT override strong rally continuation
    dec_vlm_override = verify_error_candidate(
        _cand("fp_rally_vlm_high", source="fusion", provenance=["tracking_bounce", "vlm_proposal"]),
        _ev_bounce_out(
            "wide",
            rally_continued=True,
            rally_continuation_frames=4,
            vlm_available=True,
            vlm_agrees_error=True,
            vlm_agrees_result=True,
            vlm_outcome_confidence=0.90,
        ),
    )
    assert dec_vlm_override.decision == "rejected_non_error"
    assert dec_vlm_override.primary_reason == DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT


def test_weak_rally_continuation_abstains_uncertain():
    dec = verify_error_candidate(
        _cand("weak_cont"),
        _ev_bounce_out("long", rally_continued=True, rally_continuation_frames=2),
    )
    assert dec.decision == "uncertain"
    assert dec.result is None
    assert DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT in dec.reason_codes


def test_suppress_distractors_stationary_and_velocity_outlier():
    dec_static = verify_error_candidate(
        _cand("fp_logo"),
        _ev_bounce_out("wide", is_static_distractor=True),
    )
    assert dec_static.decision == "rejected_non_error"
    assert dec_static.primary_reason == DecisionReasonCode.STATIC_DISTRACTOR_REJECTED

    dec_stat = verify_error_candidate(
        _cand("fp_dead"),
        _ev_bounce_out("long", is_stationary_ball=True),
    )
    assert dec_stat.decision == "rejected_non_error"
    assert dec_stat.primary_reason == DecisionReasonCode.STATIONARY_BALL_REJECTED

    dec_vel = verify_error_candidate(
        _cand("fp_outlier"),
        _ev_bounce_out("wide", is_velocity_outlier=True),
    )
    assert dec_vel.decision == "rejected_non_error"
    assert dec_vel.primary_reason == DecisionReasonCode.VELOCITY_OUTLIER_REJECTED


def test_suppress_clean_in_bounds_bounce():
    dec = verify_error_candidate(_cand("fp_in"), _ev_bounce_in(clearance_m=0.85, unc_m=0.20))
    assert dec.decision == "rejected_non_error"
    assert dec.result is None
    assert dec.primary_reason == DecisionReasonCode.BOUNCE_IN_BOUNDS_VERIFIED
    assert dec.confidence > 0.90


def test_suppress_vlm_only_hallucination_with_clean_tracking():
    cand = _cand("fp_vlm_only", source="vlm_proposal", proposed_result="long", provenance=["vlm_proposal"])
    ev = ErrorEvidence(
        observed_frames=14,
        observed_coverage=0.95,
        max_occluded_gap=0,
        ball_confidence_min=0.8,
        ball_confidence_mean=0.9,
        ball_occluded_at_event=False,
        vlm_available=True,
        vlm_agrees_error=True,
        vlm_agrees_result=True,
        vlm_outcome_confidence=0.90,
    )
    dec = verify_error_candidate(cand, ev)
    assert dec.decision == "rejected_non_error"
    assert dec.result is None
    assert dec.primary_reason == DecisionReasonCode.VLM_ONLY_UNCORROBORATED_REJECTED
    assert DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW in dec.reason_codes


def test_vlm_only_with_occluded_ball_abstains_uncertain():
    cand = _cand("vlm_occ", source="vlm_proposal", proposed_result="wide", provenance=["vlm_proposal"])
    ev = ErrorEvidence(
        observed_frames=2,
        observed_coverage=0.20,
        max_occluded_gap=3,
        ball_occluded_at_event=True,
        vlm_available=True,
        vlm_agrees_error=True,
        vlm_outcome_confidence=0.90,
    )
    dec = verify_error_candidate(cand, ev)
    assert dec.decision == "uncertain"
    assert dec.result is None
    assert dec.primary_reason == DecisionReasonCode.VLM_ONLY_BALL_OCCLUDED


def test_net_event_outside_net_band_with_valid_homography_rejected():
    dec = verify_error_candidate(
        _cand("fp_net_far", source="tracking_net", proposed_result="net"),
        _ev_net_error(in_net_band=False, homography_score=0.90),
    )
    assert dec.decision == "rejected_non_error"
    assert dec.primary_reason == DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW


# ---------------------------------------------------------------------------
# 3. Recall on real errors
# ---------------------------------------------------------------------------


def test_confirm_real_errors_all_types():
    dec_wide = verify_error_candidate(_cand("tp_wide"), _ev_bounce_out("wide", margin_m=0.45))
    assert dec_wide.decision == "confirmed_error"
    assert dec_wide.result == "wide"
    assert dec_wide.primary_reason == DecisionReasonCode.BOUNCE_OUT_WIDE_VERIFIED
    assert dec_wide.confidence >= 0.78

    dec_long = verify_error_candidate(_cand("tp_long"), _ev_bounce_out("long", margin_m=0.60))
    assert dec_long.decision == "confirmed_error"
    assert dec_long.result == "long"
    assert dec_long.primary_reason == DecisionReasonCode.BOUNCE_OUT_LONG_VERIFIED
    assert dec_long.confidence >= 0.78

    dec_net = verify_error_candidate(
        _cand("tp_net", source="tracking_net", proposed_result="net"),
        _ev_net_error(),
    )
    assert dec_net.decision == "confirmed_error"
    assert dec_net.result == "net"
    assert dec_net.primary_reason == DecisionReasonCode.NET_CONTACT_VERIFIED
    assert dec_net.confidence >= 0.78

    dec_df = verify_error_candidate(
        _cand("tp_df", source="double_fault", proposed_result="double_fault"),
        ErrorEvidence(
            observed_frames=0,
            observed_coverage=0.0,
            ball_occluded_at_event=True,
            is_double_fault=True,
            serve_number=2,
        ),
    )
    assert dec_df.decision == "confirmed_error"
    assert dec_df.result == "double_fault"
    assert dec_df.primary_reason == DecisionReasonCode.DOUBLE_FAULT_VERIFIED
    assert dec_df.confidence >= 0.78


def test_double_fault_rejected_from_fast_path_on_first_serve():
    dec = verify_error_candidate(
        _cand("bad_df_1", source="double_fault", proposed_result="double_fault"),
        ErrorEvidence(is_double_fault=True, serve_number=1, observed_frames=1, observed_coverage=0.1),
    )
    assert dec.decision != "confirmed_error"
    assert dec.result is None


def test_tracking_only_error_confirmed_when_vlm_unavailable_or_low_conf_in_play():
    # VLM unavailable
    dec_no_vlm = verify_error_candidate(_cand("trk_only_1"), _ev_bounce_out("long", vlm_available=False))
    assert dec_no_vlm.decision == "confirmed_error"
    assert dec_no_vlm.result == "long"

    # VLM said in_play with LOW confidence -> strong tracking physics wins
    dec_low_vlm = verify_error_candidate(
        _cand("trk_only_2"),
        _ev_bounce_out(
            "wide",
            margin_m=0.55,
            vlm_available=True,
            vlm_agrees_error=False,
            vlm_agrees_result=False,
            vlm_in_play_signal=True,
            vlm_outcome_confidence=0.33,
        ),
    )
    assert dec_low_vlm.decision == "confirmed_error"
    assert dec_low_vlm.result == "wide"


def test_kinematic_stop_with_vlm_consensus_confirmed():
    dec = verify_error_candidate(
        _cand("stop_vlm", source="fusion", proposed_result="long", provenance=["tracking_stop", "vlm_proposal"]),
        ErrorEvidence(
            observed_frames=10,
            observed_coverage=0.88,
            max_occluded_gap=0,
            ball_confidence_min=0.70,
            ball_confidence_mean=0.85,
            contact_refined=True,
            is_kinematic_stop=True,
            vlm_available=True,
            vlm_agrees_error=True,
            vlm_agrees_result=True,
            vlm_outcome_confidence=0.90,
        ),
    )
    assert dec.decision == "confirmed_error"
    assert dec.result == "long"
    assert DecisionReasonCode.KINEMATIC_STOP_AND_DEAD_BALL in dec.reason_codes
    assert DecisionReasonCode.MULTI_SIGNAL_CONSENSUS in dec.reason_codes


# ---------------------------------------------------------------------------
# 4. Uncertain / TEM honesty gates & borderline tie-breaker
# ---------------------------------------------------------------------------


def test_uncertain_gates_for_honesty():
    # Occluded ball
    d_occ = verify_error_candidate(_cand("u_occ"), _ev_bounce_out("long", ball_occluded_at_event=True))
    assert d_occ.decision == "uncertain"
    assert d_occ.primary_reason == DecisionReasonCode.BALL_OCCLUDED_AT_EVENT

    # Insufficient frames / gap
    d_frames = verify_error_candidate(
        _cand("u_frames"),
        _ev_bounce_out("long", observed_frames=2, observed_coverage=0.25),
    )
    assert d_frames.decision == "uncertain"
    assert d_frames.primary_reason == DecisionReasonCode.INSUFFICIENT_OBSERVED_FRAMES

    d_gap = verify_error_candidate(_cand("u_gap"), _ev_bounce_out("long", max_occluded_gap=3))
    assert d_gap.decision == "uncertain"
    assert d_gap.primary_reason == DecisionReasonCode.INSUFFICIENT_OBSERVED_FRAMES

    # Missing / low-score / low line support / drifted homography
    d_h = verify_error_candidate(_cand("u_h"), _ev_bounce_out("wide", homography_score=0.45))
    assert d_h.decision == "uncertain"
    assert d_h.primary_reason == DecisionReasonCode.HOMOGRAPHY_UNAVAILABLE_OR_LOW_SCORE

    d_ls = verify_error_candidate(_cand("u_ls"), _ev_bounce_out("wide", line_support_score=0.10))
    assert d_ls.decision == "uncertain"
    assert d_ls.primary_reason == DecisionReasonCode.HOMOGRAPHY_UNAVAILABLE_OR_LOW_SCORE

    d_drift = verify_error_candidate(_cand("u_drift"), _ev_bounce_out("long", drift_ok=False))
    assert d_drift.decision == "uncertain"
    assert d_drift.primary_reason == DecisionReasonCode.CAMERA_DRIFT_DETECTED

    # Manual calibration (homography>=0.9, line_support==0.30) passes
    d_manual = verify_error_candidate(
        _cand("ok_manual"),
        _ev_bounce_out("long", homography_score=0.95, line_support_score=0.30, margin_m=0.55),
    )
    assert d_manual.decision == "confirmed_error"

    # Too close to line
    d_line = verify_error_candidate(_cand("u_line"), _ev_bounce_out("wide", margin_m=0.12, unc_m=0.20))
    assert d_line.decision == "uncertain"
    assert d_line.primary_reason == DecisionReasonCode.TOO_CLOSE_TO_LINE_FOR_MONOCULAR_CV

    # Ambiguous target half & bounce on hitter half
    d_half = verify_error_candidate(_cand("u_half"), _ev_bounce_out("long", target_half_known=False))
    assert d_half.decision == "uncertain"
    assert d_half.primary_reason == DecisionReasonCode.AMBIGUOUS_TARGET_HALF

    d_wrong = verify_error_candidate(
        _cand("u_wrong"),
        _ev_bounce_out("long", bounce_on_target_half=False, bounce_result_hint="wrong_half"),
    )
    assert d_wrong.decision == "uncertain"
    assert d_wrong.primary_reason == DecisionReasonCode.BOUNCE_ON_HITTER_HALF

    # Net unverified without homography
    d_net_noh = verify_error_candidate(
        _cand("u_net_noh", source="tracking_net", proposed_result="net"),
        _ev_net_error(in_net_band=None, homography_score=0.0),
    )
    assert d_net_noh.decision == "uncertain"
    assert d_net_noh.primary_reason == DecisionReasonCode.NET_CONTACT_UNVERIFIED_NO_HOMOGRAPHY

    # Player identity uncertain (flag & require_player_identity=True)
    d_pid = verify_error_candidate(_cand("u_pid"), _ev_bounce_out("long", player_identity_uncertain=True))
    assert d_pid.decision == "uncertain"
    assert d_pid.primary_reason == DecisionReasonCode.PLAYER_IDENTITY_UNCERTAIN

    d_pid_req = verify_error_candidate(
        _cand("u_pid_req"),
        _ev_bounce_out("long", player_identity_conf=None),
        require_player_identity=True,
    )
    assert d_pid_req.decision == "uncertain"
    assert d_pid_req.primary_reason == DecisionReasonCode.PLAYER_IDENTITY_UNCERTAIN

    # Strong tracking vs VLM conflict (in_play high conf OR different error type high conf)
    d_conf1 = verify_error_candidate(
        _cand("u_conf1"),
        _ev_bounce_out(
            "long",
            vlm_available=True,
            vlm_agrees_error=False,
            vlm_agrees_result=False,
            vlm_in_play_signal=True,
            vlm_outcome_confidence=0.90,
        ),
    )
    assert d_conf1.decision == "uncertain"
    assert d_conf1.primary_reason == DecisionReasonCode.TRACKING_VLM_CONFLICT

    d_conf2 = verify_error_candidate(
        _cand("u_conf2", source="tracking_net", proposed_result="net"),
        _ev_net_error(
            vlm_available=True,
            vlm_agrees_error=True,
            vlm_agrees_result=False,
            vlm_outcome_confidence=0.85,
        ),
    )
    assert d_conf2.decision == "uncertain"
    assert d_conf2.primary_reason == DecisionReasonCode.TRACKING_VLM_CONFLICT


def test_borderline_vlm_tiebreaker_bounded_and_cannot_override_hard_gates():
    # Hard gate: tie-breaker must NEVER even be called on rally continuation
    called = []

    def _never_called(c, e, p):
        called.append(c.candidate_id)
        return 0.12

    d_hard = verify_error_candidate(
        _cand("hard_veto"),
        _ev_bounce_out("long", rally_continued=True, rally_continuation_frames=5),
        vlm_tiebreaker=_never_called,
    )
    assert d_hard.decision == "rejected_non_error"
    assert called == []

    # Borderline stop-only candidate (p around ~0.60): even huge +0.99 nudge is clamped to +0.12!
    ev_mid = ErrorEvidence(
        observed_frames=10,
        observed_coverage=0.88,
        ball_confidence_min=0.70,
        ball_confidence_mean=0.85,
        is_kinematic_stop=True,
    )
    cand_stop = _cand("mid_stop", source="tracking_stop", proposed_result="long")
    raw_p = score_error_probability(ev_mid)
    assert 0.30 < raw_p < 0.65

    d_clamped = verify_error_candidate(cand_stop, ev_mid, vlm_tiebreaker=lambda c, e, p: 0.99)
    assert d_clamped.decision == "uncertain"
    assert d_clamped.primary_reason == DecisionReasonCode.BORDERLINE_VLM_TIEBREAK_UNRESOLVED
    assert math.isclose(d_clamped.metadata["vlm_tiebreak_delta"], 0.12, abs_tol=1e-9)
    assert math.isclose(d_clamped.confidence, raw_p + 0.12, abs_tol=1e-9)

    # Borderline candidate close to tau_confirm (0.70 + 0.10 = 0.80 >= 0.78) resolves to confirmed
    cfg = default_decision_model()
    cfg.tau_confirm = min(0.95, raw_p + 0.08)
    d_nudge_ok = verify_error_candidate(cand_stop, ev_mid, cfg, vlm_tiebreaker=lambda c, e, p: {"delta": 0.10})
    assert d_nudge_ok.decision == "confirmed_error"
    assert d_nudge_ok.result == "long"

    # Borderline conflict response downgrades cleanly
    d_conflict = verify_error_candidate(cand_stop, ev_mid, vlm_tiebreaker=lambda c, e, p: {"rally_continued": True})
    assert d_conflict.decision == "uncertain"
    assert d_conflict.primary_reason == DecisionReasonCode.TRACKING_VLM_CONFLICT


# ---------------------------------------------------------------------------
# 5. Serialization, validation & calibration fitting
# ---------------------------------------------------------------------------


def test_config_roundtrip_and_validation_errors(tmp_path: Path):
    cfg = default_decision_model()
    assert cfg.model_version == DEFAULT_MODEL_VERSION
    assert cfg.schema_version == MODEL_SCHEMA_VERSION
    path = tmp_path / "nested" / "model.json"
    cfg.save_json(path)
    loaded = DecisionModelConfig.load_json(path)
    assert loaded.to_dict() == cfg.to_dict()

    # Candidate & Evidence round-trip
    cand = _cand("rt1", source="fusion", provenance=["tracking_bounce", "vlm_proposal"], error_id="err_1")
    assert ErrorCandidate.from_dict(cand.to_dict()).to_dict() == cand.to_dict()
    ev = _ev_bounce_out("wide", margin_m=0.50)
    assert ErrorEvidence.from_dict(ev.to_dict()).to_dict() == ev.to_dict()

    # Bad JSON validation checks
    bad_base = cfg.to_dict()

    for mutator in (
        lambda d: d.update({"schema_version": "wrong.v9"}),
        lambda d: d.update({"weights": d["weights"][:-1]}),
        lambda d: d.update({"stds": [0.0] + d["stds"][1:]}),
        lambda d: d.update({"temperature": 0.0}),
        lambda d: d.update({"temperature": -1.5}),
        lambda d: d.update({"tau_reject": 0.80, "tau_confirm": 0.70}),
        lambda d: d.update({"tau_confirm": 1.2}),
        lambda d: d.update({"bias": float("nan")}),
        lambda d: d.update({"feature_names": ["dup", "dup"] + d["feature_names"][2:]}),
        lambda d: d.pop("bias"),
    ):
        copy = json.loads(json.dumps(bad_base))
        mutator(copy)
        with pytest.raises(ValueError):
            DecisionModelConfig.from_dict(copy)


def test_temperature_and_threshold_behavior():
    cfg_sharp = default_decision_model()
    cfg_sharp.temperature = 0.5
    cfg_soft = default_decision_model()
    cfg_soft.temperature = 3.0

    ev_pos = _ev_bounce_out("long", margin_m=0.45)
    p_sharp = score_error_probability(ev_pos, cfg_sharp)
    p_soft = score_error_probability(ev_pos, cfg_soft)
    assert p_sharp > p_soft > 0.5

    # Raising tau_confirm above raw_p pushes candidate to uncertain
    cfg_strict = default_decision_model()
    cfg_strict.tau_confirm = 0.99
    dec = verify_error_candidate(_cand("strict"), ev_pos, cfg_strict)
    assert dec.decision == "uncertain"
    assert dec.primary_reason == DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE


def test_fit_logistic_weights_convergence_and_calibration():
    rng = random.Random(42)
    train_samples = []
    val_samples = []
    for split, count in ((train_samples, 80), (val_samples, 40)):
        for i in range(count):
            is_err = i % 2 == 0
            if is_err:
                if rng.random() < 0.5:
                    ev = _ev_bounce_out(
                        rng.choice(["wide", "long"]),
                        margin_m=rng.uniform(0.30, 1.20),
                        observed_coverage=rng.uniform(0.65, 1.0),
                        ball_confidence_mean=rng.uniform(0.65, 0.98),
                    )
                else:
                    ev = _ev_net_error(
                        speed_drop_ratio=rng.uniform(0.15, 0.55),
                        post_net_drop_frames=rng.randint(2, 4),
                        ball_confidence_mean=rng.uniform(0.65, 0.98),
                    )
                split.append((ev, 1))
            else:
                if rng.random() < 0.5:
                    ev = _ev_bounce_in(
                        clearance_m=rng.uniform(0.35, 1.50),
                        observed_coverage=rng.uniform(0.65, 1.0),
                    )
                else:
                    ev = _ev_bounce_out(
                        "long",
                        rally_continued=True,
                        rally_continuation_frames=rng.randint(3, 6),
                    )
                split.append({"evidence": ev.to_dict(), "label": 0})

    base = default_decision_model()
    fitted = fit_logistic_weights(
        train_samples,
        l2_reg=0.5,
        lr=0.25,
        epochs=400,
        base_config=base,
        val_samples=val_samples,
        model_version="test-fit-v1",
    )
    assert fitted.model_version == "test-fit-v1"
    assert 0.25 <= fitted.temperature <= 5.0

    val_evs = [ErrorEvidence.from_dict(s["evidence"]) if isinstance(s, dict) else s[0] for s in val_samples]
    val_y = [s["label"] if isinstance(s, dict) else s[1] for s in val_samples]
    naive_probs = [0.5] * len(val_y)
    fitted_probs = [score_error_probability(ev, fitted) for ev in val_evs]

    assert compute_nll(fitted_probs, val_y) < compute_nll(naive_probs, val_y) * 0.25
    assert compute_brier_score(fitted_probs, val_y) < compute_brier_score(naive_probs, val_y) * 0.15
    assert fitted.metadata["val_nll_after_temp"] <= fitted.metadata["val_nll_before_temp"] + 1e-6


# ---------------------------------------------------------------------------
# 6. MeasuredValue contract
# ---------------------------------------------------------------------------


def test_to_measured_result_honors_tenniserror_invariant():
    cases = [
        (_cand("m_wide"), _ev_bounce_out("wide"), "wide", False),
        (_cand("m_long"), _ev_bounce_out("long"), "long", False),
        (_cand("m_net", source="tracking_net", proposed_result="net"), _ev_net_error(), "net", False),
        (
            _cand("m_df", source="double_fault", proposed_result="double_fault"),
            ErrorEvidence(is_double_fault=True, serve_number=2),
            None,
            True,
        ),
        (_cand("m_rej"), _ev_bounce_in(), None, True),
        (_cand("m_unc"), _ev_bounce_out("long", ball_occluded_at_event=True), None, True),
    ]
    for cand, ev, expected_val, expected_unc in cases:
        dec = verify_error_candidate(cand, ev)
        mv = dec.to_measured_result(evidence_frame_idx=cand.frame_idx)
        assert isinstance(mv, MeasuredValue)
        assert mv.value == expected_val
        assert mv.uncertain is expected_unc
        if mv.value is None:
            assert mv.uncertain is True
        if dec.decision == "rejected_non_error":
            assert mv.reason is not None and mv.reason.startswith("rejected_non_error:")


# ---------------------------------------------------------------------------
# 7. Stage 1 temporal dedupe & evidence extraction
# ---------------------------------------------------------------------------


def test_generate_error_candidates_dedupe_provenance_and_manifest_immutability():
    cands = generate_error_candidates(
        ball_events=[
            {"kind": "bounce_candidate", "frame_idx": 60, "t_s": 2.00, "x_m": 10.2, "y_m": 2.0},
            {"kind": "net_contact_candidate", "frame_idx": 180, "t_s": 6.00, "x_m": 5.0, "y_m": 11.9},
        ],
        kinematic_stops=[
            {"frame_idx": 63, "t_s": 2.10, "speed_drop_ratio": 0.2},
        ],
        vlm_strokes=[
            {"t_s": 2.15, "outcome": "out_wide", "outcome_confidence": "low"},  # low conf MUST be kept!
            {"t_s": 4.00, "outcome": "in_play", "outcome_confidence": "high"},  # not an error proposal
            {"t_s": 9.00, "outcome": "out_long", "outcome_confidence": "medium"},
        ],
        manifest_rows=[
            {"error_id": "e1", "t_result_s": 12.0, "result": {"value": "wide"}},
            {"error_id": "e2", "t_result_s": 12.2, "result": {"value": "long"}},  # distinct error_id: NEVER merge!
        ],
        serve_rows=[
            {"serve_id": "s_df", "t_s": 2.05, "serve_number": 2, "double_fault": True},  # isolated from bounce!
        ],
        dedupe_window_s=0.5,
    )
    # Expected clusters:
    # 1. fusion bounce+stop+vlm @ 2.00
    # 2. isolated double_fault @ 2.05
    # 3. tracking_net @ 6.00
    # 4. vlm_proposal @ 9.00
    # 5. manifest e1 @ 12.0
    # 6. manifest e2 @ 12.2
    assert len(cands) == 6
    fused = next(c for c in cands if c.source == "fusion")
    assert set(fused.provenance) == {"tracking_bounce", "tracking_stop", "vlm_proposal"}
    assert fused.proposed_result == "wide"
    assert any(c.source == "double_fault" for c in cands)
    assert {c.error_id for c in cands if c.source == "manifest_row"} == {"e1", "e2"}


def test_extract_error_evidence_handles_objects_dicts_and_low_fps():
    obs = [
        SimpleNamespace(frame_idx=i, t_s=i / 30.0, state="observed", confidence=0.85)
        for i in range(45, 76)
    ]
    ball_event = {
        "kind": "bounce_candidate",
        "frame_idx": 60,
        "t_s": 2.0,
        "x_m": 10.3,
        "y_m": 3.0,
        "kinematics": {
            "delta_vy": 420.0,
            "curvature_peak": 12.5,
            "observed_frames_window": 10,
            "max_gap_window": 0,
        },
    }
    court_cal = SimpleNamespace(reprojection_score=0.91, line_support_score=0.77, uncertainty_m=0.18)
    bounce_clearance = {
        "signed_clearance_m": -0.30,
        "abs_clearance_m": 0.30,
        "on_target_half": True,
        "candidate_result": "wide",
        "sigma_x_m": 0.22,
        "sigma_y_m": 0.35,
    }
    ev_normal = extract_error_evidence(
        ball_observations=obs,
        ball_event=ball_event,
        court_cal=court_cal,
        bounce_clearance=bounce_clearance,
        drift_ok=True,
        target_half="far",
        contact_info={"refined": True, "dist_torso": 1.1, "turn_angle_deg": 78.0},
        player_identity={"role": "tracked", "confidence": 0.92},
        vlm_stroke={"outcome": "out_wide", "outcome_confidence": "medium"},
        low_fps=False,
    )
    ev_low_fps = extract_error_evidence(
        ball_observations=obs,
        ball_event=ball_event,
        court_cal=court_cal,
        bounce_clearance=bounce_clearance,
        drift_ok=True,
        target_half="far",
        low_fps=True,
    )
    assert ev_normal.observed_frames == 31
    assert ev_normal.observed_coverage == 1.0
    assert ev_normal.contact_refined is True
    assert ev_normal.vlm_outcome_confidence == pytest.approx(0.66)
    assert ev_normal.vlm_agrees_result is True
    assert ev_normal.uncertainty_m == pytest.approx(0.22)
    assert ev_low_fps.uncertainty_m == pytest.approx(0.22 * 1.35)
    assert ev_low_fps.line_margin_ratio < ev_normal.line_margin_ratio


# ---------------------------------------------------------------------------
# 8. Synthetic physics-realistic benchmark (>= 60 mixed events)
# ---------------------------------------------------------------------------


def test_synthetic_benchmark_precision_recall_fpr_and_honesty():
    """Evaluate 72 mixed events across all categories and assert strict metrics."""
    rng = random.Random(2026)
    cases: list[tuple[ErrorCandidate, ErrorEvidence, str]] = []
    idx = 0

    def _add(cand: ErrorCandidate, ev: ErrorEvidence, gt: str) -> None:
        nonlocal idx
        cand.candidate_id = f"bench_{idx:03d}"
        idx += 1
        cases.append((cand, ev, gt))

    # 28 Real errors (8 wide, 8 long, 6 net, 3 double_fault, 3 stop+VLM)
    for _ in range(8):
        _add(
            _cand(source="tracking_bounce", proposed_result="wide"),
            _ev_bounce_out(
                "wide",
                margin_m=rng.uniform(0.32, 0.95),
                unc_m=rng.uniform(0.14, 0.22),
                observed_coverage=rng.uniform(0.75, 1.0),
                vlm_available=rng.random() < 0.7,
                vlm_agrees_error=True,
                vlm_agrees_result=True,
                vlm_outcome_confidence=rng.choice([0.33, 0.66, 0.90]),
            ),
            "error",
        )
    for _ in range(8):
        _add(
            _cand(source="tracking_bounce", proposed_result="long"),
            _ev_bounce_out(
                "long",
                margin_m=rng.uniform(0.38, 1.20),
                unc_m=rng.uniform(0.16, 0.24),
                observed_coverage=rng.uniform(0.72, 1.0),
                vlm_available=rng.random() < 0.6,
                vlm_agrees_error=False,
                vlm_agrees_result=False,
                vlm_in_play_signal=True,
                vlm_outcome_confidence=0.33,  # low-conf VLM miss
            ),
            "error",
        )
    for _ in range(6):
        _add(
            _cand(source="tracking_net", proposed_result="net"),
            _ev_net_error(
                speed_drop_ratio=rng.uniform(0.15, 0.55),
                post_net_drop_frames=rng.randint(2, 4),
                observed_coverage=rng.uniform(0.70, 1.0),
            ),
            "error",
        )
    for _ in range(3):
        _add(
            _cand(source="double_fault", proposed_result="double_fault"),
            ErrorEvidence(is_double_fault=True, serve_number=2, observed_frames=2, observed_coverage=0.2),
            "error",
        )
    for _ in range(3):
        _add(
            _cand(source="fusion", proposed_result="long", provenance=["tracking_stop", "vlm_proposal"]),
            ErrorEvidence(
                observed_frames=10,
                observed_coverage=0.88,
                ball_confidence_mean=0.86,
                contact_refined=True,
                is_kinematic_stop=True,
                vlm_available=True,
                vlm_agrees_error=True,
                vlm_agrees_result=True,
                vlm_outcome_confidence=0.90,
            ),
            "error",
        )

    # 28 Clear non-errors (6 in-bounds, 6 rally continuation, 4 net rollover, 3 static, 3 stationary, 2 vel outlier, 4 VLM hallucinations)
    for _ in range(6):
        _add(_cand(), _ev_bounce_in(clearance_m=rng.uniform(0.40, 1.60), unc_m=0.20), "non_error")
    for _ in range(6):
        _add(
            _cand(),
            _ev_bounce_out("long", rally_continued=True, rally_continuation_frames=rng.randint(3, 7)),
            "non_error",
        )
    for _ in range(4):
        _add(
            _cand(source="tracking_net", proposed_result="net"),
            _ev_net_error(net_crossed_back=True, rally_continuation_frames=4),
            "non_error",
        )
    for _ in range(3):
        _add(_cand(), _ev_bounce_out("wide", is_static_distractor=True), "non_error")
    for _ in range(3):
        _add(_cand(), _ev_bounce_out("long", is_stationary_ball=True), "non_error")
    for _ in range(2):
        _add(_cand(), _ev_bounce_out("wide", is_velocity_outlier=True), "non_error")
    for _ in range(4):
        _add(
            _cand(source="vlm_proposal", proposed_result="long", provenance=["vlm_proposal"]),
            ErrorEvidence(
                observed_frames=12,
                observed_coverage=0.92,
                ball_confidence_mean=0.88,
                vlm_available=True,
                vlm_agrees_error=True,
                vlm_outcome_confidence=0.90,
            ),
            "non_error",
        )

    # 16 Ambiguous / uncertain cases (must abstain honestly!)
    ambiguous_evs = [
        (_cand(), _ev_bounce_out("long", ball_occluded_at_event=True)),
        (_cand(), _ev_bounce_out("wide", ball_occluded_at_event=True)),
        (_cand(), _ev_bounce_out("long", observed_frames=2, observed_coverage=0.25)),
        (_cand(), _ev_bounce_out("wide", max_occluded_gap=3)),
        (_cand(), _ev_bounce_out("wide", homography_score=0.40)),
        (_cand(), _ev_bounce_out("long", line_support_score=0.12)),
        (_cand(), _ev_bounce_out("long", drift_ok=False)),
        (_cand(), _ev_bounce_out("wide", margin_m=0.08, unc_m=0.22)),
        (_cand(), _ev_bounce_out("long", margin_m=0.15, unc_m=0.25)),
        (_cand(), _ev_bounce_out("long", target_half_known=False)),
        (_cand(), _ev_bounce_out("long", bounce_on_target_half=False, bounce_result_hint="wrong_half")),
        (_cand(source="tracking_net", proposed_result="net"), _ev_net_error(in_net_band=None, homography_score=0.0)),
        (_cand(), _ev_bounce_out("long", player_identity_uncertain=True)),
        (_cand(), _ev_bounce_out("long", vlm_available=True, vlm_in_play_signal=True, vlm_agrees_error=False, vlm_outcome_confidence=0.90)),
        (_cand(source="tracking_net", proposed_result="net"), _ev_net_error(vlm_available=True, vlm_agrees_error=True, vlm_agrees_result=False, vlm_outcome_confidence=0.88)),
        (_cand(source="vlm_proposal", proposed_result="wide", provenance=["vlm_proposal"]), ErrorEvidence(observed_frames=2, observed_coverage=0.2, ball_occluded_at_event=True, vlm_available=True, vlm_agrees_error=True, vlm_outcome_confidence=0.90)),
    ]
    for cand, ev in ambiguous_evs:
        _add(cand, ev, "ambiguous")

    assert len(cases) == 72
    ev_map = {cand.candidate_id: ev for cand, ev, _ in cases}
    decisions = decide_errors(candidates=[c for c, _, _ in cases], evidence_by_candidate=ev_map)

    tp = fp = fn = tn = amb_uncertain = amb_confirmed = 0
    for (_, _, gt), dec in zip(cases, decisions):
        if gt == "error":
            if dec.decision == "confirmed_error":
                tp += 1
            elif dec.decision == "rejected_non_error":
                fn += 1
        elif gt == "non_error":
            if dec.decision == "confirmed_error":
                fp += 1
            elif dec.decision == "rejected_non_error":
                tn += 1
        else:
            if dec.decision == "uncertain":
                amb_uncertain += 1
            elif dec.decision == "confirmed_error":
                amb_confirmed += 1

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    assert precision >= 0.90, f"precision={precision:.3f} (tp={tp}, fp={fp})"
    assert recall >= 0.90, f"recall={recall:.3f} (tp={tp}, fn={fn})"
    assert fpr <= 0.10, f"fpr={fpr:.3f} (fp={fp}, tn={tn})"
    assert amb_uncertain == 16
    assert amb_confirmed == 0
    assert (tp, fp, fn, tn) == (28, 0, 0, 28)
