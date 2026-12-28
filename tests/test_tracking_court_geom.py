"""Tests for ITF singles boundaries, service boxes, calibration, and bounce calls."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from courtside.tracking.court_geom import (
    CENTER_X_M,
    COURT_L,
    COURT_W,
    NET_Y_M,
    SERVICE_BOXES,
    SINGLES_BOUNDS,
    SINGLES_X_MAX_M,
    SINGLES_X_MIN_M,
    CourtCalibration,
    _reprojection_score,
    classify_bounce,
    compute_bounce_clearance,
    detect_court_calibration,
    image_to_court_m,
    is_valid_homography_geometry,
    point_in_polygon,
    project_net_band_polygon,
    project_player_position,
    uncertainty_at_point,
    verify_calibration_drift,
)


def _draw_synthetic_court(w: int = 800, h: int = 600):
    corners = [(200.0, 100.0), (600.0, 100.0), (740.0, 520.0), (60.0, 520.0)]
    cal = detect_court_calibration(None, manual_corners=corners)
    assert cal is not None
    img = np.full((h, w, 3), (45, 95, 45), dtype=np.uint8)
    lines = [
        ((0, 0), (COURT_W, 0)),
        ((0, COURT_L), (COURT_W, COURT_L)),
        ((0, 0), (0, COURT_L)),
        ((COURT_W, 0), (COURT_W, COURT_L)),
        ((SINGLES_X_MIN_M, 0), (SINGLES_X_MIN_M, COURT_L)),
        ((SINGLES_X_MAX_M, 0), (SINGLES_X_MAX_M, COURT_L)),
        ((SINGLES_X_MIN_M, 5.485), (SINGLES_X_MAX_M, 5.485)),
        ((SINGLES_X_MIN_M, COURT_L - 5.485), (SINGLES_X_MAX_M, COURT_L - 5.485)),
        ((CENTER_X_M, 5.485), (CENTER_X_M, COURT_L - 5.485)),
    ]
    for p0, p1 in lines:
        pts = np.array([[p0, p1]], dtype=np.float64)
        proj = cv2.perspectiveTransform(pts, cal.H_inv)[0]
        cv2.line(
            img,
            (int(round(proj[0, 0])), int(round(proj[0, 1]))),
            (int(round(proj[1, 0])), int(round(proj[1, 1]))),
            (250, 250, 250),
            3,
        )
    return img, corners


def test_canonical_singles_and_service_box_bounds():
    assert SINGLES_BOUNDS == pytest.approx((1.37, 0.0, 9.60, 23.77))
    assert NET_Y_M == pytest.approx(11.885)
    assert set(SERVICE_BOXES.keys()) == {"far_deuce", "far_ad", "near_deuce", "near_ad"}

    # Far deuce (camera left of center, between far service line and net)
    fd = SERVICE_BOXES["far_deuce"]
    assert fd[0] == pytest.approx(1.37) and fd[2] == pytest.approx(5.485)
    assert fd[1] == pytest.approx(5.485) and fd[3] == pytest.approx(11.885)

    # Near deuce (camera right of center, between net and near service line)
    nd = SERVICE_BOXES["near_deuce"]
    assert nd[0] == pytest.approx(5.485) and nd[2] == pytest.approx(9.60)
    assert nd[1] == pytest.approx(11.885) and nd[3] == pytest.approx(18.285)


def test_manual_corner_calibration_and_drift():
    img, corners = _draw_synthetic_court()
    cal = detect_court_calibration(img, manual_corners=corners)
    assert cal is not None
    assert cal.method == "manual_corners"
    assert cal.reprojection_score > 0.95
    assert cal.line_support_score > 0.60

    # Round-trip far-left & near-right corners
    fl = image_to_court_m(cal, corners[0])
    nr = image_to_court_m(cal, corners[2])
    assert fl == pytest.approx((0.0, 0.0), abs=0.05)
    assert nr == pytest.approx((COURT_W, COURT_L), abs=0.05)

    # Drift check passes on identical frames, fails on blank frame at end
    ok_res = verify_calibration_drift([img, img, img], cal)
    assert ok_res["ok"] is True

    blank = np.zeros_like(img)
    bad_res = verify_calibration_drift([img, img, blank], cal)
    assert bad_res["ok"] is False


def test_classify_bounce_in_out_and_close_line_abstention():
    _, corners = _draw_synthetic_court()
    cal = detect_court_calibration(None, manual_corners=corners)
    assert cal is not None

    # Clearly inside far singles court
    r_in = classify_bounce(5.0, 4.0, "far", cal, uncertainty_m=0.15)
    assert r_in.value == "in" and r_in.uncertain is False

    # Clearly out long past far baseline (y = -0.8)
    r_long = classify_bounce(5.0, -0.8, "far", cal, uncertainty_m=0.15)
    assert r_long.value == "out_long" and r_long.uncertain is False

    # Clearly out wide past singles sideline (x = 1.37 - 0.6 = 0.77, inside doubles alley!)
    r_wide = classify_bounce(0.77, 4.0, "far", cal, uncertainty_m=0.15)
    assert r_wide.value == "out_wide" and r_wide.uncertain is False

    # Too close to singles sideline (1.37 + 0.04 = 1.41, margin 0.15) -> ABSTAIN!
    r_close = classify_bounce(1.41, 4.0, "far", cal, uncertainty_m=0.15)
    assert r_close.value is None
    assert r_close.uncertain is True
    assert r_close.reason == "too_close_to_line_for_monocular_cv"

    # Net contact
    r_net = classify_bounce(5.0, NET_Y_M, "far", cal, is_net_contact=True)
    assert r_net.value == "net" and r_net.uncertain is False

    # Serve box check: in far_deuce vs out long past far service line vs out wide across center
    sb_in = classify_bounce(3.5, 8.5, "far", cal, target_box="deuce", uncertainty_m=0.15)
    assert sb_in.value == "in"
    sb_long = classify_bounce(3.5, 4.8, "far", cal, target_box="deuce", uncertainty_m=0.15)
    assert sb_long.value == "out_long"
    sb_wide = classify_bounce(6.2, 8.5, "far", cal, target_box="deuce", uncertainty_m=0.15)
    assert sb_wide.value == "out_wide"


def test_project_player_position_separate_from_ball():
    img, corners = _draw_synthetic_court()
    cal = detect_court_calibration(img, manual_corners=corners)
    assert cal is not None

    # Far-side player standing slightly behind far baseline (x=5.5, y=-0.8) -> zone 4, runway A
    px_far = cv2.perspectiveTransform(
        np.array([[[5.5, -0.8]]], dtype=np.float64), cal.H_inv
    )[0, 0]
    p_far = project_player_position((float(px_far[0]), float(px_far[1])), cal)
    assert p_far["uncertain"] is False
    assert p_far["half"] == "far"
    assert p_far["court_zone"] == 4
    assert p_far["runway"] == "A"

    # Near-side player standing wide right in doubles alley at baseline -> zone 3, runway C, side right
    px_near = cv2.perspectiveTransform(
        np.array([[[10.2, 23.5]]], dtype=np.float64), cal.H_inv
    )[0, 0]
    p_near = project_player_position((float(px_near[0]), float(px_near[1])), cal)
    assert p_near["uncertain"] is False
    assert p_near["half"] == "near"
    assert p_near["court_zone"] == 3
    assert p_near["runway"] == "C"
    assert p_near["runway_side"] == "right"

    # Low-score calibration abstains
    bad_cal = detect_court_calibration(None, manual_corners=corners)
    assert bad_cal is not None
    bad_cal.reprojection_score = 0.2
    assert project_player_position((400.0, 300.0), bad_cal)["uncertain"] is True


def test_is_valid_homography_geometry_and_reprojection_score(monkeypatch):
    img, corners = _draw_synthetic_court()
    cal = detect_court_calibration(img, manual_corners=corners)
    assert cal is not None
    assert is_valid_homography_geometry(cal) is True
    assert _reprojection_score(cal.H, cal.H_inv, frame_size=cal.frame_size) > 0.95

    # Without frame_size, valid quad still passes
    cal_no_fs = detect_court_calibration(None, manual_corners=corners)
    assert cal_no_fs is not None
    assert is_valid_homography_geometry(cal_no_fs) is True

    # Flipped winding (swap far_left & far_right) -> negative signed area -> invalid
    flipped_corners = [corners[1], corners[0], corners[2], corners[3]]
    flipped = detect_court_calibration(None, manual_corners=flipped_corners)
    assert flipped is not None
    assert is_valid_homography_geometry(flipped) is False
    assert flipped.reprojection_score == 0.0
    assert _reprojection_score(flipped.H, flipped.H_inv) == 0.0

    # Non-convex / bowtie quad -> invalid
    bowtie = [(200.0, 100.0), (740.0, 520.0), (600.0, 100.0), (60.0, 520.0)]
    bow_cal = detect_court_calibration(None, manual_corners=bowtie)
    assert bow_cal is not None
    assert is_valid_homography_geometry(bow_cal) is False
    assert bow_cal.reprojection_score == 0.0

    # Horizon-crossing / vanishing flip (NaN / sign flip in homogeneous w) -> invalid
    bad_h_inv = cal.H_inv.copy()
    bad_h_inv[2, 1] = -0.2
    bad_h = np.linalg.inv(bad_h_inv)
    vanish_cal = CourtCalibration(
        H=bad_h,
        H_inv=bad_h_inv,
        reprojection_score=1.0,
        line_support_score=0.9,
        method="line_model",
        frame_size=(800, 600),
    )
    assert is_valid_homography_geometry(vanish_cal) is False
    assert _reprojection_score(bad_h, bad_h_inv, frame_size=(800, 600)) == 0.0

    # Tiny area relative to frame_size -> invalid
    tiny_corners = [(400.0, 300.0), (420.0, 300.0), (422.0, 320.0), (398.0, 320.0)]
    tiny_cal = detect_court_calibration(img, manual_corners=tiny_corners)
    assert tiny_cal is not None
    assert is_valid_homography_geometry(tiny_cal) is False
    assert tiny_cal.reprojection_score == 0.0

    # Non-finite matrix -> invalid
    nan_cal = CourtCalibration(
        H=np.full((3, 3), np.nan),
        H_inv=np.eye(3),
        reprojection_score=1.0,
        line_support_score=1.0,
        method="quad_detector",
    )
    assert is_valid_homography_geometry(nan_cal) is False

    # Auto-detector returning a degenerate flipped homography must be rejected
    monkeypatch.setattr(
        "courtside.tracking.court_geom._detect_court_quad",
        lambda _img: flipped.H,
    )
    monkeypatch.setattr(
        "courtside.tracking.court_geom._detect_court_lines",
        lambda _img: None,
    )
    assert detect_court_calibration(img) is None


def test_uncertainty_at_point_is_anisotropic_and_scales_with_depth_and_fps():
    _, corners = _draw_synthetic_court()
    cal = detect_court_calibration(None, manual_corners=corners)
    assert cal is not None

    # Use smaller floor so we observe pure Jacobian perspective scaling
    cal.uncertainty_m = 0.02
    sx_far, sy_far = uncertainty_at_point(cal, CENTER_X_M, 0.5, sigma_px=2.5)
    sx_near, sy_near = uncertainty_at_point(cal, CENTER_X_M, 23.0, sigma_px=2.5)
    assert sx_far > sx_near
    assert sy_far > sy_near
    # Perspective foreshortening makes depth uncertainty larger than lateral uncertainty
    assert sy_far > sx_far

    # low_fps scales by 1.35
    sx_low, sy_low = uncertainty_at_point(cal, CENTER_X_M, 0.5, sigma_px=2.5, low_fps=True)
    assert sx_low == pytest.approx(sx_far * 1.35)
    assert sy_low == pytest.approx(sy_far * 1.35)

    # Floor respected
    cal.uncertainty_m = 0.40
    assert uncertainty_at_point(cal, CENTER_X_M, 23.0, sigma_px=0.1) == pytest.approx((0.40, 0.40))

    # None or degenerate cal returns (0.25, 0.25) (scaled by 1.35 if low_fps)
    assert uncertainty_at_point(None, 5.0, 5.0) == pytest.approx((0.25, 0.25))
    assert uncertainty_at_point(None, 5.0, 5.0, low_fps=True) == pytest.approx((0.25 * 1.35, 0.25 * 1.35))

    flipped = detect_court_calibration(None, manual_corners=[corners[1], corners[0], corners[2], corners[3]])
    assert flipped is not None
    assert uncertainty_at_point(flipped, 5.0, 5.0) == pytest.approx((0.25, 0.25))


def test_project_net_band_polygon_and_point_in_polygon():
    _, corners = _draw_synthetic_court()
    cal = detect_court_calibration(None, manual_corners=corners)
    assert cal is not None

    poly = project_net_band_polygon(cal)
    assert poly is not None
    assert len(poly) == 10  # 5 top + 5 bottom samples

    # Center ground net point projects to image space inside the padded net band
    net_mid_ground = cv2.perspectiveTransform(
        np.array([[[CENTER_X_M, NET_Y_M]]], dtype=np.float64), cal.H_inv
    )[0, 0]
    gx, gy = float(net_mid_ground[0]), float(net_mid_ground[1])
    assert point_in_polygon(gx, gy, poly) is True
    # Slightly above ground net line (mid-net cord) is strictly inside
    assert point_in_polygon(gx, gy - 20.0, poly) is True
    # Far above net or on near baseline is outside
    assert point_in_polygon(gx, gy - 150.0, poly) is False
    assert point_in_polygon(gx, 520.0, poly) is False
    # Outside sidelines laterally is outside
    assert point_in_polygon(20.0, gy - 10.0, poly) is False

    # Degenerate or None calibration returns None
    assert project_net_band_polygon(None) is None
    flipped = detect_court_calibration(None, manual_corners=[corners[1], corners[0], corners[2], corners[3]])
    assert flipped is not None
    assert project_net_band_polygon(flipped) is None

    # Pure point_in_polygon edge checks
    sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_polygon(5.0, 5.0, sq) is True
    assert point_in_polygon(0.0, 5.0, sq) is True  # on edge
    assert point_in_polygon(15.0, 5.0, sq) is False
    assert point_in_polygon(1.0, 1.0, [(0.0, 0.0), (1.0, 1.0)]) is False
    assert point_in_polygon(float("nan"), 1.0, sq) is False


def test_compute_bounce_clearance_itf_line_width_and_wrong_half():
    # Just outside nominal singles sideline (1.37) by 0.03m -> STILL IN with 0.025 + 0.015 pad!
    clr_line = compute_bounce_clearance(1.34, 5.0, "far")
    assert clr_line["on_target_half"] is True
    assert clr_line["candidate_result"] == "in"
    assert clr_line["d_wide_m"] == pytest.approx(0.01)
    assert clr_line["signed_clearance_m"] > 0.0

    # Just past nominal far baseline (0.0) by 0.05m -> STILL IN with 0.05 + 0.015 pad!
    clr_base = compute_bounce_clearance(5.0, -0.05, "far")
    assert clr_base["candidate_result"] == "in"
    assert clr_base["d_long_m"] == pytest.approx(0.015)

    # Clearly wide
    clr_wide = compute_bounce_clearance(0.50, 5.0, "far")
    assert clr_wide["candidate_result"] == "wide"
    assert clr_wide["signed_clearance_m"] < 0.0
    assert clr_wide["abs_clearance_m"] == pytest.approx(abs(clr_wide["signed_clearance_m"]))

    # Clearly long past near baseline
    clr_long_near = compute_bounce_clearance(5.0, COURT_L + 0.50, "near")
    assert clr_long_near["on_target_half"] is True
    assert clr_long_near["candidate_result"] == "long"

    # Bounce on hitter's half (near half when targeting far) -> wrong_half
    clr_wrong_far = compute_bounce_clearance(5.0, 18.0, "far")
    assert clr_wrong_far["on_target_half"] is False
    assert clr_wrong_far["candidate_result"] == "wrong_half"
    assert clr_wrong_far["signed_clearance_m"] < 0.0

    # Symmetrically for targeting near
    clr_wrong_near = compute_bounce_clearance(5.0, 4.0, "near")
    assert clr_wrong_near["on_target_half"] is False
    assert clr_wrong_near["candidate_result"] == "wrong_half"


def test_verify_calibration_drift_sampling_cap_and_shift():
    img, corners = _draw_synthetic_court()
    cal = detect_court_calibration(img, manual_corners=corners)
    assert cal is not None

    # Empty input preserves keys cleanly
    empty_res = verify_calibration_drift([], cal)
    assert empty_res["ok"] is False
    assert empty_res["scores"] == []
    assert empty_res["sampled_indices"] == []
    assert empty_res["median_shift_px"] is None

    # Long clip (300 frames @ 30fps, 0.5s step) caps at <=12 samples and keeps 0, 150, 299
    frames = [img] * 300
    res = verify_calibration_drift(frames, cal, sample_step_s=0.5, fps=30.0)
    assert res["ok"] is True
    assert len(res["sampled_indices"]) <= 12
    assert 0 in res["sampled_indices"]
    assert 150 in res["sampled_indices"]
    assert 299 in res["sampled_indices"]
    assert len(res["scores"]) == len(res["sampled_indices"])
    assert res["median_shift_px"] == pytest.approx(0.0, abs=0.25)

    # Shifted frame reports non-zero median_shift_px
    M = np.float32([[1, 0, 12.0], [0, 1, 5.0]])
    shifted = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    shift_res = verify_calibration_drift([img, shifted, shifted], cal)
    assert shift_res["median_shift_px"] is not None
    assert shift_res["median_shift_px"] > 8.0


def test_classify_bounce_hardening_guards():
    img, corners = _draw_synthetic_court()
    cal = detect_court_calibration(img, manual_corners=corners)
    assert cal is not None

    # 1. Camera drift forces abstention (even on net contact)
    r_drift = classify_bounce(5.0, 4.0, "far", cal, drift_ok=False)
    assert r_drift.value is None and r_drift.uncertain is True
    assert r_drift.reason == "camera_drift_detected"
    r_drift_net = classify_bounce(5.0, NET_Y_M, "far", cal, is_net_contact=True, drift_ok=False)
    assert r_drift_net.value is None and r_drift_net.reason == "camera_drift_detected"

    # 2. Non-manual calibration with low line_support_score abstains
    auto_low = CourtCalibration(
        H=cal.H,
        H_inv=cal.H_inv,
        reprojection_score=0.98,
        line_support_score=0.10,
        method="line_model",
        frame_size=cal.frame_size,
    )
    r_low_sup = classify_bounce(5.0, 4.0, "far", auto_low, min_line_support=0.30)
    assert r_low_sup.value is None and r_low_sup.uncertain is True
    assert r_low_sup.reason == "homography_low_score"

    # 3. Invalid homography geometry abstains
    flipped = detect_court_calibration(None, manual_corners=[corners[1], corners[0], corners[2], corners[3]])
    assert flipped is not None
    flipped.reprojection_score = 0.99  # force past reproj gate to test geometry gate
    r_geom = classify_bounce(5.0, 4.0, "far", flipped)
    assert r_geom.value is None and r_geom.uncertain is True
    assert r_geom.reason == "homography_invalid_geometry"

    # 4. Net-side check: bounce on hitter's half abstains instead of calling "in"
    r_wrong_far = classify_bounce(5.0, 18.0, "far", cal, uncertainty_m=0.15)
    assert r_wrong_far.value is None and r_wrong_far.uncertain is True
    assert r_wrong_far.reason == "bounce_on_hitter_half"

    r_wrong_near = classify_bounce(5.0, 4.0, "near", cal, uncertainty_m=0.15)
    assert r_wrong_near.value is None and r_wrong_near.uncertain is True
    assert r_wrong_near.reason == "bounce_on_hitter_half"

    # 5. Net contact when cal is None abstains unless net_verified=True
    r_net_no_cal = classify_bounce(None, None, "far", None, is_net_contact=True)
    assert r_net_no_cal.value is None and r_net_no_cal.uncertain is True
    assert r_net_no_cal.reason == "net_contact_unverified_no_homography"

    r_net_false = classify_bounce(5.0, NET_Y_M, "far", cal, is_net_contact=True, net_verified=False)
    assert r_net_false.value is None and r_net_false.uncertain is True
    assert r_net_false.reason == "net_contact_unverified_no_homography"

    r_net_verified = classify_bounce(None, None, "far", None, is_net_contact=True, net_verified=True)
    assert r_net_verified.value == "net" and r_net_verified.uncertain is False

    # 6. Anisotropic uncertainty abstains farther from far baseline than near baseline
    # Use a cal with tiny baseline floor so Jacobian drives margin
    aniso_cal = CourtCalibration(
        H=cal.H,
        H_inv=cal.H_inv,
        reprojection_score=0.99,
        line_support_score=0.80,
        method="manual_corners",
        uncertainty_m=0.02,
        frame_size=cal.frame_size,
    )
    _sx_f, sy_f = uncertainty_at_point(aniso_cal, 5.0, 0.25)
    _sx_n, sy_n = uncertainty_at_point(aniso_cal, 5.0, COURT_L - 0.25)
    assert sy_f > sy_n
    # Place ball at midpoint between near and far depth uncertainties from baseline
    offset_m = 0.5 * (sy_f + sy_n) - 0.065  # adjust for ITF baseline+ball pad
    assert offset_m > 0.0
    r_far_edge = classify_bounce(5.0, offset_m, "far", aniso_cal)
    r_near_edge = classify_bounce(5.0, COURT_L - offset_m, "near", aniso_cal)
    assert r_far_edge.value is None and r_far_edge.reason == "too_close_to_line_for_monocular_cv"
    assert r_near_edge.value == "in" and r_near_edge.uncertain is False

    # 7. ball_radius_px shifts contact point downward in image (toward near baseline, +y_m)
    r_no_rad = classify_bounce(5.0, -0.25, "far", cal, uncertainty_m=0.10)
    assert r_no_rad.value == "out_long"
    # Shifting downward by 12 px at far baseline moves ball toward/inside court (y_m increases)
    r_with_rad = classify_bounce(5.0, -0.25, "far", cal, uncertainty_m=0.10, ball_radius_px=12.0)
    assert r_with_rad.value != "out_long" or r_with_rad.uncertain is True


def test_homography_validation_handles_nan_inf_huge_without_warnings():
    import warnings

    _, corners = _draw_synthetic_court()
    cal = detect_court_calibration(None, manual_corners=corners)
    assert cal is not None

    non_finite_or_zero = [
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
        np.zeros((3, 3), dtype=np.float64),
        np.full((3, 3), 1e200),
    ]
    huge_mats = [
        np.array([[1e200, 1e199, 0.0], [1e199, 1e200, 0.0], [0.0, 0.0, 1e200]]),
        np.array([[1e308, -1e308, 0.0], [1e308, 1e308, 0.0], [0.0, 0.0, 1e308]]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for mat in non_finite_or_zero:
            bad_h = CourtCalibration(
                H=mat,
                H_inv=cal.H_inv,
                reprojection_score=1.0,
                line_support_score=1.0,
                method="line_model",
            )
            bad_hi = CourtCalibration(
                H=cal.H,
                H_inv=mat,
                reprojection_score=1.0,
                line_support_score=1.0,
                method="line_model",
            )
            assert is_valid_homography_geometry(bad_h) is False
            assert is_valid_homography_geometry(bad_hi) is False
            assert _reprojection_score(mat, cal.H_inv) == 0.0
            assert _reprojection_score(cal.H, mat) == 0.0

        for mat in huge_mats:
            huge_h = CourtCalibration(
                H=mat,
                H_inv=cal.H_inv,
                reprojection_score=1.0,
                line_support_score=1.0,
                method="line_model",
            )
            huge_hi = CourtCalibration(
                H=cal.H,
                H_inv=mat,
                reprojection_score=1.0,
                line_support_score=1.0,
                method="line_model",
            )
            _ = is_valid_homography_geometry(huge_h)
            _ = is_valid_homography_geometry(huge_hi)
            assert _reprojection_score(mat, cal.H_inv) == 0.0
            assert _reprojection_score(cal.H, mat) == 0.0

        # Scale-invariant valid homography (1e-8 * H) stays valid without underflow
        assert _reprojection_score(cal.H * 1e-8, cal.H_inv * 1e8) > 0.95
