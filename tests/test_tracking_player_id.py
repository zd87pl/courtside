"""Tests for persistent player identity across end changes and conflict abstention."""

from __future__ import annotations

from pathlib import Path

import cv2

from courtside.pose import L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI

import pytest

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


def _draw_multipart_player_scene(
    *,
    near_shirt_bgr: tuple[int, int, int],
    near_shorts_bgr: tuple[int, int, int],
    near_head_bgr: tuple[int, int, int],
    far_shirt_bgr: tuple[int, int, int],
    far_shorts_bgr: tuple[int, int, int],
    far_head_bgr: tuple[int, int, int],
    n_frames: int = 8,
) -> tuple[list[np.ndarray], list[PersonDetection]]:
    """Synthesize two singles players with distinct shirt, shorts, and headwear regions."""
    frames: list[np.ndarray] = []
    dets: list[PersonDetection] = []
    for i in range(n_frames):
        frame = np.full((360, 640, 3), (85, 115, 70), dtype=np.uint8)
        # Far player bbox: x in [290..350], y in [30..150] (bh=120)
        fx1, fy1, fx2, fy2 = 290, 30, 350, 150
        frame[fy1 : fy1 + 22, fx1 + 12 : fx2 - 12] = far_head_bgr
        frame[fy1 + 22 : fy1 + 64, fx1 + 10 : fx2 - 10] = far_shirt_bgr
        frame[fy1 + 64 : fy1 + 98, fx1 + 10 : fx2 - 10] = far_shorts_bgr

        # Near player bbox: x in [270..370], y in [180..340] (bh=160)
        nx1, ny1, nx2, ny2 = 270, 180, 370, 340
        frame[ny1 : ny1 + 28, nx1 + 20 : nx2 - 20] = near_head_bgr
        frame[ny1 + 28 : ny1 + 86, nx1 + 16 : nx2 - 16] = near_shirt_bgr
        frame[ny1 + 86 : ny1 + 132, nx1 + 16 : nx2 - 16] = near_shorts_bgr

        frames.append(frame)
        dets.append(PersonDetection(frame_idx=i, t_s=i / 30.0, bbox=(fx1, fy1, fx2, fy2), kpts=None, track_id=101))
        dets.append(PersonDetection(frame_idx=i, t_s=i / 30.0, bbox=(nx1, ny1, nx2, ny2), kpts=None, track_id=202))
    return frames, dets


def test_same_shirt_players_distinguished_by_shorts_and_headwear_across_end_change():
    """Both players wear white shirts; tracked wears navy shorts + red hat, opponent wears white shorts + no hat."""
    profile = TrackedPlayerProfile(
        player_id="P1",
        player_name="Maddie",
        shirt_color="white",
        shorts_color="navy",
        headwear="red",
        handedness="left",
        opponent_shirt_color="white",
        opponent_headwear="no hat",
        opponent_name="Elena",
    )
    matcher = IdentityMatcher(profile)

    WHITE = (242, 242, 242)
    NAVY = (105, 35, 18)   # BGR dark navy
    RED = (25, 25, 225)    # BGR red cap
    HAIR = (55, 85, 120)   # BGR warm brown hair / bare head

    # Before changeover: Tracked (P1) on NEAR, Opponent on FAR
    f1, d1 = _draw_multipart_player_scene(
        near_shirt_bgr=WHITE, near_shorts_bgr=NAVY, near_head_bgr=RED,
        far_shirt_bgr=WHITE, far_shorts_bgr=WHITE, far_head_bgr=HAIR,
    )
    m1, _obs1 = matcher.resolve_segment(f1, d1, reset_tracks=True)
    assert m1[202].player_id == "P1" and m1[202].role == "tracked" and not m1[202].uncertain
    assert m1[101].player_id == "opponent" and m1[101].role == "opponent" and not m1[101].uncertain

    # After changeover: Tracked (P1) moves to FAR, Opponent moves to NEAR
    f2, d2 = _draw_multipart_player_scene(
        near_shirt_bgr=WHITE, near_shorts_bgr=WHITE, near_head_bgr=HAIR,
        far_shirt_bgr=WHITE, far_shorts_bgr=NAVY, far_head_bgr=RED,
    )
    m2, _obs2 = matcher.resolve_segment(f2, d2, reset_tracks=True)
    assert m2[101].player_id == "P1" and m2[101].role == "tracked" and not m2[101].uncertain
    assert m2[202].player_id == "opponent" and m2[202].role == "opponent" and not m2[202].uncertain


def test_identical_outfits_on_both_players_marks_uncertain_never_guesses():
    """If both players wear indistinguishable outfits, matcher abstains (uncertain=True) instead of guessing."""
    profile = TrackedPlayerProfile(
        player_id="P1",
        player_name="Maddie",
        shirt_color="white",
        shorts_color="navy",
        headwear="no hat",
        handedness="right",
        opponent_shirt_color="white",
        opponent_headwear="no hat",
    )
    matcher = IdentityMatcher(profile)
    WHITE = (242, 242, 242)
    NAVY = (105, 35, 18)
    HAIR = (55, 85, 120)

    frames, dets = _draw_multipart_player_scene(
        near_shirt_bgr=WHITE, near_shorts_bgr=NAVY, near_head_bgr=HAIR,
        far_shirt_bgr=WHITE, far_shorts_bgr=NAVY, far_head_bgr=HAIR,
    )
    matches, obs = matcher.resolve_segment(frames, dets, reset_tracks=True)
    assert matches[101].uncertain is True and matches[101].player_id is None
    assert matches[202].uncertain is True and matches[202].player_id is None
    assert all(o.uncertain and o.player_id is None for o in obs)


def test_handedness_driven_forehand_backhand_left_and_right():
    """Verify FH/BH strictly obeys handedness: for a left-hander, backhand is on their own right side."""
    from courtside.pose import FramePose, L_HIP, L_SHO, R_HIP, R_SHO
    from courtside.tracking.ball_tracker import BallObservation
    from courtside.tracking.measurements import build_7tap_measurement

    def _pose(facing_camera: bool) -> FramePose:
        k = np.zeros((17, 3), dtype=np.float32)
        if facing_camera:
            # Facing camera: player's own left shoulder is image-right (x=340), own right is image-left (x=300)
            k[L_SHO] = [340.0, 200.0, 0.95]
            k[R_SHO] = [300.0, 200.0, 0.95]
            k[L_HIP] = [335.0, 260.0, 0.95]
            k[R_HIP] = [305.0, 260.0, 0.95]
        else:
            # Facing away (behind-the-baseline near player): own left is image-left (x=300), own right is image-right (x=340)
            k[L_SHO] = [300.0, 200.0, 0.95]
            k[R_SHO] = [340.0, 200.0, 0.95]
            k[L_HIP] = [305.0, 260.0, 0.95]
            k[R_HIP] = [335.0, 260.0, 0.95]
        return FramePose(kpts=k, bbox=(280.0, 160.0, 360.0, 320.0))

    ball_img_right = BallObservation(frame_idx=10, t_s=0.33, x_px=380.0, y_px=220.0, confidence=0.9, state="observed")
    ball_img_left = BallObservation(frame_idx=10, t_s=0.33, x_px=260.0, y_px=220.0, confidence=0.9, state="observed")
    ball_center = BallObservation(frame_idx=10, t_s=0.33, x_px=322.0, y_px=220.0, confidence=0.9, state="observed")

    # Near player facing away: image-right = player's own RIGHT side
    pose_away = _pose(facing_camera=False)
    lh_own_right = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_img_right, handedness="left")
    lh_own_left = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_img_left, handedness="left")
    rh_own_right = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_img_right, handedness="right")
    rh_own_left = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_img_left, handedness="right")

    assert lh_own_right.wing.value == "BH" and not lh_own_right.wing.uncertain
    assert lh_own_left.wing.value == "FH" and not lh_own_left.wing.uncertain
    assert rh_own_right.wing.value == "FH" and not rh_own_right.wing.uncertain
    assert rh_own_left.wing.value == "BH" and not rh_own_left.wing.uncertain

    # Far player facing camera: image-left = player's own RIGHT side
    pose_cam = _pose(facing_camera=True)
    lh_cam_own_right = build_7tap_measurement(contact_pose=pose_cam, contact_ball_obs=ball_img_left, handedness="left")
    assert lh_cam_own_right.wing.value == "BH" and not lh_cam_own_right.wing.uncertain

    # Missing handedness or ambiguous centered contact -> unknown (never guessed)
    no_hand = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_img_right, handedness=None)
    assert no_hand.wing.value is None and no_hand.wing.uncertain is True
    centered = build_7tap_measurement(contact_pose=pose_away, contact_ball_obs=ball_center, handedness="left")
    assert centered.wing.value is None and centered.wing.uncertain is True


def test_run_gpu_tracking_enforces_complete_singles_player_id(tmp_path):
    from courtside.tenniserror_schema import (
        ChartedErrorInput,
        ChartedMatchManifest,
        PlayerIdentificationError,
        TennisError7Tap,
        make_measured,
    )
    from courtside.tracking import run_gpu_tracking

    taps = TennisError7Tap(
        ball_received=make_measured(None, source="manual_chart"),
        court_zone=make_measured(None, source="manual_chart"),
        runway=make_measured(None, source="manual_chart"),
        wing=make_measured(None, source="manual_chart"),
        strike_zone=make_measured(None, source="manual_chart"),
        return_of_serve=make_measured(None, source="manual_chart"),
        result=make_measured(None, source="manual_chart"),
    )
    incomplete_manifest = ChartedMatchManifest(
        match_id="m1",
        video_filename="match.mp4",
        tracked_player=TrackedPlayerProfile(player_id="p1", shirt_color="white", handedness="left"),
        expected_error_count=1,
        errors=[ChartedErrorInput(error_id="e1", player_id="p1", t_contact_s=1.0, taps=taps)],
    )
    with pytest.raises(PlayerIdentificationError) as exc:
        run_gpu_tracking(incomplete_manifest, tmp_path / "match.mp4", tmp_path / "out")
    assert exc.value.code == "incomplete_player_identification"
    assert "shorts" in exc.value.missing_fields
    assert "opponent.headwear" in exc.value.missing_fields


def test_resolve_pose_model_path_precedence_and_autodiscovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import courtside.tracking.player_id as pid_mod
    from courtside.tracking import resolve_pose_model_path

    monkeypatch.delenv("COURTSIDE_POSE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pid_mod, "_REPO_ROOT", tmp_path)

    # Absent everywhere -> None
    assert resolve_pose_model_path(None) is None

    # 3) Local auto-discovery in weights/yolo11n-pose.pt
    auto_file = tmp_path / "weights" / "yolo11n-pose.pt"
    auto_file.parent.mkdir(parents=True)
    auto_file.write_bytes(b"auto")
    assert resolve_pose_model_path(None) == Path("weights/yolo11n-pose.pt")

    # 2) COURTSIDE_POSE_MODEL env var overrides auto-discovery
    env_file = tmp_path / "env-pose.pt"
    env_file.write_bytes(b"env")
    monkeypatch.setenv("COURTSIDE_POSE_MODEL", str(env_file))
    assert resolve_pose_model_path(None) == env_file

    # 1) Explicit model_path overrides env var
    explicit_file = tmp_path / "explicit-pose.pt"
    explicit_file.write_bytes(b"explicit")
    assert resolve_pose_model_path(explicit_file) == explicit_file


def test_detect_court_players_auto_download_and_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys
    import types
    import courtside.tracking.player_id as pid_mod
    from courtside.tracking import detect_court_players

    monkeypatch.delenv("COURTSIDE_POSE_MODEL", raising=False)
    monkeypatch.delenv("COURTSIDE_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("COURTSIDE_POSE_AUTO_DOWNLOAD", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pid_mod, "_REPO_ROOT", tmp_path)

    loaded_targets: list[str] = []

    class _FakeYOLO:
        def __init__(self, target: str):
            loaded_targets.append(target)

        def predict(self, frame, **kwargs):
            return []

    fake_mod = types.ModuleType("ultralytics")
    fake_mod.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_mod)

    frames = [np.zeros((240, 320, 3), dtype=np.uint8)]

    # Opt-out via allow_download=False -> never invokes YOLO download
    assert detect_court_players(frames, allow_download=False) == []
    assert loaded_targets == []

    # Opt-out via COURTSIDE_POSE_AUTO_DOWNLOAD=0
    monkeypatch.setenv("COURTSIDE_POSE_AUTO_DOWNLOAD", "0")
    assert detect_court_players(frames) == []
    assert loaded_targets == []

    # Default auto-download targets <repo>/weights/yolo11n-pose.pt
    monkeypatch.delenv("COURTSIDE_POSE_AUTO_DOWNLOAD", raising=False)
    assert detect_court_players(frames) == []
    assert len(loaded_targets) == 1
    assert Path(loaded_targets[0]) == tmp_path / "weights" / "yolo11n-pose.pt"


def test_select_contact_pose_exact_nearest_and_uncertain():
    from courtside.tracking import PlayerTrackObservation, select_contact_pose

    k = np.zeros((17, 3), dtype=np.float32)
    k[:, 2] = 0.9

    obs_tracked_f12 = PlayerTrackObservation(
        frame_idx=12,
        t_s=0.4,
        track_id=1,
        bbox=(100.0, 100.0, 180.0, 260.0),
        kpts=k,
        player_id="p1",
        role="tracked",
        confidence=0.92,
        uncertain=False,
        reason="multi_region_match",
    )
    obs_opponent_f10 = PlayerTrackObservation(
        frame_idx=10,
        t_s=0.33,
        track_id=2,
        bbox=(300.0, 100.0, 380.0, 260.0),
        kpts=k,
        player_id="opp",
        role="opponent",
        confidence=0.90,
        uncertain=False,
        reason="multi_region_match",
    )

    # Nearest tracked frame within max_frame_delta=3 is selected (never opponent!)
    pose, meta = select_contact_pose([obs_opponent_f10, obs_tracked_f12], contact_idx=10, max_frame_delta=3)
    assert pose is not None
    assert meta["available"] is True
    assert meta["frame_idx"] == 12
    assert meta["frame_delta"] == 2
    assert meta["reason"] == "matched_tracked_player_nearest_frame"

    # Out of window -> None
    pose_far, meta_far = select_contact_pose([obs_tracked_f12], contact_idx=20, max_frame_delta=3)
    assert pose_far is None
    assert meta_far["available"] is False
    assert meta_far["reason"] == "tracked_player_not_detected_near_contact"

    # Uncertain identity -> strictly None with uncertainty reason
    obs_uncertain = PlayerTrackObservation(
        frame_idx=10,
        t_s=0.33,
        track_id=1,
        bbox=(100.0, 100.0, 180.0, 260.0),
        kpts=k,
        player_id=None,
        role="uncertain",
        confidence=0.35,
        uncertain=True,
        reason="conflicting_outfit_ambiguous",
    )
    pose_u, meta_u = select_contact_pose([obs_uncertain], contact_idx=10)
    assert pose_u is None
    assert meta_u["available"] is False
    assert meta_u["reason"] == "player_identity_uncertain:conflicting_outfit_ambiguous"


def _write_synthetic_player_clip(
    clip_path: Path,
    *,
    p1_shirt_bgr: tuple[int, int, int],
    p1_shorts_bgr: tuple[int, int, int],
    p2_shirt_bgr: tuple[int, int, int],
    p2_shorts_bgr: tuple[int, int, int],
    n_frames: int = 12,
    fps: float = 10.0,
) -> None:
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (w, h))
    assert writer.isOpened()
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (60, 110, 60), dtype=np.uint8)
        # Player 1 (near, x=140..220): shirt y=150..210, shorts y=210..260
        frame[150:210, 140:220] = p1_shirt_bgr
        frame[210:260, 140:220] = p1_shorts_bgr
        # Player 2 (far, x=420..500): shirt y=150..210, shorts y=210..260
        frame[150:210, 420:500] = p2_shirt_bgr
        frame[210:260, 420:500] = p2_shorts_bgr
        writer.write(frame)
    writer.release()


def _make_player_kpts(cx: float, *, facing_camera: bool = False) -> np.ndarray:
    k = np.zeros((17, 3), dtype=np.float32)
    k[0] = [cx, 125.0, 0.95]  # nose
    if facing_camera:
        k[L_SHO] = [cx + 22.0, 155.0, 0.95]
        k[R_SHO] = [cx - 22.0, 155.0, 0.95]
        k[L_HIP] = [cx + 18.0, 212.0, 0.95]
        k[R_HIP] = [cx - 18.0, 212.0, 0.95]
    else:
        k[L_SHO] = [cx - 22.0, 155.0, 0.95]
        k[R_SHO] = [cx + 22.0, 155.0, 0.95]
        k[L_HIP] = [cx - 18.0, 212.0, 0.95]
        k[R_HIP] = [cx + 18.0, 212.0, 0.95]
    k[L_WRI] = [cx - 30.0, 195.0, 0.90]
    k[R_WRI] = [cx + 35.0, 185.0, 0.90]
    k[13] = [cx - 16.0, 260.0, 0.95]  # L_KNE
    k[14] = [cx + 16.0, 260.0, 0.95]  # R_KNE
    k[15] = [cx - 16.0, 305.0, 0.95]  # L_ANK
    k[16] = [cx + 16.0, 305.0, 0.95]  # R_ANK
    return k


def test_run_gpu_tracking_wires_contact_pose_and_honesty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json
    from courtside.tenniserror_schema import (
        ChartedErrorInput,
        ChartedMatchManifest,
        TennisError7Tap,
        make_measured,
    )
    from courtside.tracking import run_gpu_tracking
    from courtside.tracking.ball_tracker import CallableBallBackend

    taps = TennisError7Tap(
        ball_received=make_measured(None, source="manual_chart"),
        court_zone=make_measured(None, source="manual_chart"),
        runway=make_measured(None, source="manual_chart"),
        wing=make_measured(None, source="manual_chart"),
        strike_zone=make_measured(None, source="manual_chart"),
        return_of_serve=make_measured(None, source="manual_chart"),
        result=make_measured(None, source="manual_chart"),
    )
    manifest = ChartedMatchManifest(
        match_id="m_pose",
        video_filename="match.mp4",
        tracked_player=TrackedPlayerProfile(
            player_id="p1",
            player_name="Alex Rivera",
            shirt_color="red",
            shorts_color="white",
            headwear="no hat",
            handedness="right",
            opponent_shirt_color="blue",
            opponent_headwear="no hat",
        ),
        expected_error_count=1,
        errors=[ChartedErrorInput(error_id="err_01", player_id="p1", t_contact_s=5.0, taps=taps)],
    )

    k1 = _make_player_kpts(180.0, facing_camera=False)
    k2 = _make_player_kpts(460.0, facing_camera=True)

    def _fake_detect(frames, **kwargs):
        dets: list[PersonDetection] = []
        for idx in range(len(frames)):
            dets.append(
                PersonDetection(
                    frame_idx=idx,
                    t_s=idx / 10.0,
                    bbox=(135.0, 110.0, 225.0, 310.0),
                    confidence=0.95,
                    kpts=k1,
                    track_id=1,
                )
            )
            dets.append(
                PersonDetection(
                    frame_idx=idx,
                    t_s=idx / 10.0,
                    bbox=(415.0, 110.0, 505.0, 310.0),
                    confidence=0.95,
                    kpts=k2,
                    track_id=2,
                )
            )
        return dets

    monkeypatch.setattr("courtside.tracking.detect_court_players", _fake_detect)

    # Moving ball passing cleanly through Player 1's right side (x=245 vs cx=180) at torso height (y=185) at frame 5
    # -> right-handed FH + valid strike_zone, while not triggering static-distractor suppression.
    ball_backend = CallableBallBackend(
        lambda frames, idx: [(245.0 + (idx - 5) * 8.0, 185.0 + (idx - 5) * 1.0, 0.92)]
    )

    # Case A: Distinct outfits (red/white vs blue/black) -> real contact_pose wired into build_7tap_measurement
    out_ok = tmp_path / "out_ok"
    _write_synthetic_player_clip(
        out_ok / "error_clips" / "err_01.mp4",
        p1_shirt_bgr=(25, 25, 225),   # red
        p1_shorts_bgr=(235, 235, 235),  # white
        p2_shirt_bgr=(225, 70, 25),   # blue
        p2_shorts_bgr=(25, 25, 25),   # black
    )
    run_gpu_tracking(
        manifest,
        tmp_path / "match.mp4",
        out_ok,
        device="cpu",
        ball_backend=ball_backend,
        pre_shot_s=0.5,
    )
    doc_ok = json.loads((out_ok / "tracking" / "err_01.json").read_text())
    assert doc_ok["contact_pose"]["available"] is True
    assert doc_ok["contact_pose"]["player_id"] == "p1"
    assert doc_ok["measured_taps"]["wing"]["value"] == "FH"
    assert doc_ok["measured_taps"]["wing"]["uncertain"] is False
    assert doc_ok["measured_taps"]["strike_zone"]["value"] in (1, 2, 3, 4, 5)
    assert doc_ok["measured_taps"]["strike_zone"]["uncertain"] is False

    # Case B: Identical ambiguous outfits (both red/white) -> IdentityMatcher marks uncertain -> contact_pose stays None
    out_ambig = tmp_path / "out_ambig"
    _write_synthetic_player_clip(
        out_ambig / "error_clips" / "err_01.mp4",
        p1_shirt_bgr=(25, 25, 225),
        p1_shorts_bgr=(235, 235, 235),
        p2_shirt_bgr=(25, 25, 225),
        p2_shorts_bgr=(235, 235, 235),
    )
    run_gpu_tracking(
        manifest,
        tmp_path / "match.mp4",
        out_ambig,
        device="cpu",
        ball_backend=ball_backend,
        pre_shot_s=0.5,
    )
    doc_ambig = json.loads((out_ambig / "tracking" / "err_01.json").read_text())
    assert doc_ambig["contact_pose"]["available"] is False
    assert "player_identity_uncertain" in doc_ambig["contact_pose"]["reason"]
    assert doc_ambig["measured_taps"]["wing"]["value"] is None
    assert doc_ambig["measured_taps"]["wing"]["uncertain"] is True
    assert doc_ambig["measured_taps"]["strike_zone"]["value"] is None
    assert doc_ambig["measured_taps"]["strike_zone"]["uncertain"] is True
