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
    classify_bounce,
    detect_court_calibration,
    image_to_court_m,
    project_player_position,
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
