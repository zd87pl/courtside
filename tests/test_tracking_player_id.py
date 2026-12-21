"""Tests for persistent player identity across end changes and conflict abstention."""

from __future__ import annotations

import numpy as np

from courtside.tenniserror_schema import TrackedPlayerProfile
from courtside.tracking.player_id import (
    IdentityMatcher,
    PersonDetection,
    associate_person_detections,
    estimate_handedness,
)


def _make_person_kpts(
    cx: float,
    y_top: float,
    *,
    dominant: str = "left",
    swing_dx: float = 0.0,
) -> np.ndarray:
    """COCO-17 standing player skeleton with controllable striking wrist displacement."""
    k = np.zeros((17, 3), dtype=np.float32)
    coords = {
        5: (cx - 14, y_top + 25),   # L_SHO
        6: (cx + 14, y_top + 25),   # R_SHO
        7: (cx - 22, y_top + 52),   # L_ELB
        8: (cx + 22, y_top + 52),   # R_ELB
        9: (cx - 28 + (swing_dx if dominant == "left" else 0.0), y_top + 70),   # L_WRI
        10: (cx + 28 + (swing_dx if dominant == "right" else 0.0), y_top + 70), # R_WRI
        11: (cx - 11, y_top + 82),  # L_HIP
        12: (cx + 11, y_top + 82),  # R_HIP
        13: (cx - 11, y_top + 115), # L_KNE
        14: (cx + 11, y_top + 115), # R_KNE
        15: (cx - 11, y_top + 145), # L_ANK
        16: (cx + 11, y_top + 145), # R_ANK
    }
    for idx, (x, y) in coords.items():
        k[idx] = (x, y, 0.95)
    return k


def _draw_player_scene(
    *,
    near_color_bgr: tuple[int, int, int],
    far_color_bgr: tuple[int, int, int],
    near_hand: str,
    far_hand: str,
    n_frames: int = 6,
) -> tuple[list[np.ndarray], list[PersonDetection]]:
    frames: list[np.ndarray] = []
    dets: list[PersonDetection] = []
    for i in range(n_frames):
        img = np.full((360, 480, 3), (45, 95, 45), dtype=np.uint8)
        swing = 26.0 * (1 if i % 2 == 1 else 0)

        # Far player (small bbox near top, track_id=101)
        fx1, fy1, fx2, fy2 = 210, 30, 270, 175
        img[fy1 + 22 : fy1 + 88, fx1 + 12 : fx2 - 12] = far_color_bgr
        dets.append(
            PersonDetection(
                frame_idx=i,
                t_s=i / 30.0,
                bbox=(fx1, fy1, fx2, fy2),
                kpts=_make_person_kpts(240.0, fy1, dominant=far_hand, swing_dx=swing),
                track_id=101,
            )
        )

        # Near player (large bbox near bottom, track_id=202)
        nx1, ny1, nx2, ny2 = 200, 195, 280, 345
        img[ny1 + 22 : ny1 + 88, nx1 + 14 : nx2 - 14] = near_color_bgr
        dets.append(
            PersonDetection(
                frame_idx=i,
                t_s=i / 30.0,
                bbox=(nx1, ny1, nx2, ny2),
                kpts=_make_person_kpts(240.0, ny1, dominant=near_hand, swing_dx=swing),
                track_id=202,
            )
        )
        frames.append(img)
    return frames, dets


def test_end_change_swap_preserves_persistent_identity():
    profile = TrackedPlayerProfile(
        player_id="P1",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    matcher = IdentityMatcher(profile)
    WHITE = (242, 242, 242)
    BLACK = (22, 22, 22)

    # Point 1: White-shirt LH (P1) on NEAR side, Black-shirt RH (opponent) on FAR side
    f1, d1 = _draw_player_scene(
        near_color_bgr=WHITE, far_color_bgr=BLACK, near_hand="left", far_hand="right"
    )
    m1, obs1 = matcher.resolve_segment(f1, d1, reset_tracks=True)
    assert m1[202].player_id == "P1" and m1[202].role == "tracked" and not m1[202].uncertain
    assert m1[101].player_id == "opponent" and m1[101].role == "opponent" and not m1[101].uncertain
    assert any(o.player_id == "P1" and o.court_side == "near" for o in obs1)

    # End change! Spatial tracks reset; White-shirt LH (P1) moves to FAR side (track 101),
    # Black-shirt RH (opponent) moves to NEAR side (track 202).
    f2, d2 = _draw_player_scene(
        near_color_bgr=BLACK, far_color_bgr=WHITE, near_hand="right", far_hand="left"
    )
    m2, obs2 = matcher.resolve_segment(f2, d2, reset_tracks=True)
    assert m2[101].player_id == "P1" and m2[101].role == "tracked" and not m2[101].uncertain
    assert m2[202].player_id == "opponent" and m2[202].role == "opponent" and not m2[202].uncertain
    assert any(o.player_id == "P1" and o.court_side == "far" for o in obs2)
    assert any(o.player_id == "opponent" and o.court_side == "near" for o in obs2)


def test_color_handedness_conflict_abstains():
    profile = TrackedPlayerProfile(
        player_id="P1",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    matcher = IdentityMatcher(profile)
    WHITE = (242, 242, 242)
    BLACK = (22, 22, 22)

    # CONFLICT: White shirt (looks like P1) swinging RIGHT-handed (conflicts with LH profile!)
    frames, dets = _draw_player_scene(
        near_color_bgr=WHITE, far_color_bgr=BLACK, near_hand="right", far_hand="right"
    )
    matches, _obs = matcher.resolve_segment(frames, dets, reset_tracks=True)
    assert matches[202].uncertain is True
    assert matches[202].player_id is None
    assert matches[202].reason == "color_handedness_conflict"
    assert matches[202].confidence < 0.5


def test_ambiguous_shirt_color_abstains():
    profile = TrackedPlayerProfile(
        player_id="P1",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    matcher = IdentityMatcher(profile)
    GRAY = (128, 128, 128)
    frames, dets = _draw_player_scene(
        near_color_bgr=GRAY, far_color_bgr=GRAY, near_hand="left", far_hand="right"
    )
    matches, _obs = matcher.resolve_segment(frames, dets, reset_tracks=True)
    assert matches[101].uncertain is True
    assert matches[101].player_id is None
    assert matches[101].reason == "ambiguous_shirt_color"
    assert matches[202].uncertain is True
    assert matches[202].player_id is None


def test_estimate_handedness_and_iou_associator():
    per_frame = [
        [
            PersonDetection(
                frame_idx=i,
                t_s=i / 30.0,
                bbox=(100.0 + i * 2.0, 100.0, 160.0 + i * 2.0, 250.0),
                kpts=_make_person_kpts(130.0 + i * 2.0, 100.0, dominant="left", swing_dx=(24.0 if i % 2 else 0.0)),
            )
        ]
        for i in range(6)
    ]
    tracked = associate_person_detections(per_frame)
    assert len({d.track_id for d in tracked}) == 1
    dom, conf, count = estimate_handedness(tracked)
    assert dom == "left"
    assert conf > 0.6
    assert count >= 3
