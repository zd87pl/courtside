from courtside.tracking.ball_tracker import BallObservation, refine_exit_states


def _o(i, state, x=None, y=None):
    return BallObservation(frame_idx=i, t_s=i / 30, state=state, x_px=x, y_px=y, confidence=0.9 if x else 0.0)


def test_edge_exit_marks_gap_out_of_frame():
    seq = [_o(0, "observed", 1800, 400), _o(1, "observed", 1890, 390), _o(2, "lost"), _o(3, "occluded")]
    out = refine_exit_states(seq, 1920, 1080)
    assert [o.state for o in out[2:]] == ["out_of_frame", "out_of_frame"]
    assert all(o.x_px is None for o in out[2:])


def test_mid_frame_gap_stays_occluded():
    seq = [_o(0, "observed", 900, 500), _o(1, "occluded"), _o(2, "observed", 920, 480)]
    assert refine_exit_states(seq, 1920, 1080)[1].state == "occluded"


def test_static_false_positive_demoted():
    seq = [_o(i, "observed", 950 + (i % 2), 113) for i in range(8)]
    out = refine_exit_states(seq, 1920, 1080)
    assert all(o.state == "lost" and o.x_px is None for o in out)


def test_extrapolated_exit_after_fast_flight():
    seq = [_o(0, "observed", 300, 300), _o(1, "observed", 200, 250)] + [_o(i, "lost") for i in range(2, 8)]
    out = refine_exit_states(seq, 1920, 1080)
    assert out[2].state == "lost" and out[4].state == "out_of_frame" and out[7].state == "out_of_frame"


def test_mid_frame_predicted_out_becomes_occluded():
    from courtside.tracking.ball_tracker import BallObservation, refine_exit_states
    obs = [BallObservation(frame_idx=i, t_s=i / 30, x_px=900.0 + 3 * i, y_px=500.0 + 2 * i, confidence=0.9, state="observed") for i in range(6)]
    obs += [BallObservation(frame_idx=i, t_s=i / 30, x_px=None, y_px=None, confidence=0.0, state="out_of_frame") for i in range(6, 12)]
    out = refine_exit_states(obs, 1920, 1080)
    assert all(o.state == "occluded" for o in out[6:])
