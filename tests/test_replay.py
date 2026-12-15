"""Checks of the stream-replay harness's mechanics: resampling, the simulated clock,
latency, frame dropping. No cached clips, models or Blender needed (numpy only).

  python -m pytest tests/test_replay.py      or      python tests/test_replay.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocap import replay  # noqa: E402


def fake_track(n=90, fps=30.0):
    rng = np.random.default_rng(0)
    cam = np.zeros((n, 4), np.float32)
    cam[:, 0], cam[:, 3] = 1.0, 1          # 1 px pan per source frame, scale 1
    cam[5, 3] = 0                          # one frame without a flow estimate
    return {"pose_px": rng.normal(size=(n, 33, 5)).astype(np.float32),
            "face_bs": rng.normal(size=(n, 52)).astype(np.float32),
            "frame_id": np.arange(n), "cam": cam,
            "fps": np.float64(fps), "size": np.array([720, 1280]), "video": np.array("x.mp4"),
            "arkit": np.array(["a"] * 52)}


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class LagSolver(replay.LiveSolver):
    """Commits frame k - lag on every push; each push costs `cost` seconds of fake time."""
    name = "lag"

    def __init__(self, clock, lag=0, cost=0.0):
        self.clock, self.lag, self.cost = clock, lag, cost

    def reset(self, *a):
        super().reset(*a)
        self.seen = []

    def push(self, k, frame, sam_frame):
        self.clock.t += self.cost
        self.seen.append(k)
        i = k - self.lag
        return {i: {"joints": np.full((33, 3), float(i)), "src": int(frame["frame_id"])}} if i >= 0 else {}

    def flush(self):
        last = self.seen[-1]
        return {i: {"joints": np.full((33, 3), float(i)), "src": -1} for i in range(last - self.lag + 1, last + 1)}

    def take_meta(self):
        return {"human_leg_len": 0.8}


def test_resample_picks_every_third_frame_and_composes_camera():
    trk, _sam, src = replay.resample(fake_track(), None, 10.0)
    assert float(trk["fps"]) == 10.0
    assert list(src[:4]) == [0, 3, 6, 9] and len(src) == 30
    assert list(trk["frame_id"][:4]) == [0, 3, 6, 9]
    # three source frames of 1 px pan each = 3 px, except the group holding the
    # frame without a flow estimate (frames 4-6 -> 2 px)
    assert np.allclose(trk["cam"][1, :2], [3, 0]) and np.allclose(trk["cam"][2, :2], [2, 0])
    assert trk["cam"][1, 3] == 1
    assert trk["arkit"].shape == (52,)            # per-clip fields untouched


def test_resample_pads_short_sam():
    sam = {"valid": np.ones(40, bool), "kp3d": np.zeros((40, 70, 3), np.float32), "size": np.array([720, 1280])}
    _trk, s, _src = replay.resample(fake_track(), sam, 10.0)
    assert s["valid"].shape == (30,) and s["valid"][:14].all() and not s["valid"][14:].any()
    assert np.isnan(s["kp3d"][-1]).all()


def test_latency_is_lag_plus_compute():
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    take, t = replay.replay(LagSolver(clock, lag=2, cost=0.02), trk, None, clock=clock)
    assert t["coverage"] == 1.0 and t["pushed"] == 30
    assert abs(t["lat_p50"] - (0.2 + 0.02)) < 1e-6         # 2 frames at 10 fps + 20 ms
    assert t["within_budget"]
    assert np.allclose(take["joints"][:, 0, 0], np.arange(30))
    assert take["human_leg_len"] == 0.8 and take["fps"] == 10.0


def test_tracker_cost_counts_toward_latency():
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    _take, t = replay.replay(LagSolver(clock, lag=0, cost=0.0), trk, None, track_ms=47, clock=clock)
    assert abs(t["lat_p50"] - 0.047) < 1e-6


def test_slow_solver_drops_frames_and_holds_the_pose():
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    solver = LagSolver(clock, lag=0, cost=0.25)              # 2.5 frame periods per push
    take, t = replay.replay(solver, trk, None, clock=clock)
    assert t["pushed"] < 30 and t["fps_in"] < 10
    assert solver.seen[:3] == [0, 2, 5]                      # always the newest arrived frame
    assert t["lat_max"] < 0.25 + 0.1 + 1e-6                  # never more than one busy period behind
    # frames never committed show the last committed pose
    assert take["joints"][1, 0, 0] == 0 and take["joints"][3, 0, 0] == 2


def test_queue_policy_keeps_every_frame_and_latency_grows():
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    _take, t = replay.replay(LagSolver(clock, cost=0.15), trk, None, policy="queue", clock=clock)
    assert t["pushed"] == 30 and t["coverage"] == 1.0
    assert t["lat_max"] > 1.0 and not t["within_budget"]


def test_native_rate_is_a_no_op():
    trk0 = fake_track()
    trk, _s, src = replay.resample(trk0, None, 60.0)
    assert float(trk["fps"]) == 30.0 and len(src) == 90
    assert np.array_equal(trk["cam"], trk0["cam"])


# ---------------------------------------------------------------- built-in solvers
# The real solver needs scipy and real tracking, so these swap in a stand-in with the
# same contract: root x is measured from the window's first frame, like solve_root.
def _fake_solve_module():
    import types
    m = types.ModuleType("mocap.solve")
    m.TAKE_FRAME_KEYS = ("joints", "root")
    m.calls = []

    def solve_arrays(trk, sam=None, focal=0.8, log=print, audio=True):
        fid = trk["frame_id"].astype(float)
        m.calls.append((int(fid[0]), int(fid[-1])))
        x = 0.1 * fid
        root = np.stack([x - x[0], np.zeros_like(x), np.full_like(x, 0.9)], 1)
        return {"joints": np.repeat(fid[:, None, None], 33, 1).repeat(3, 2), "root": root,
                "fps": float(trk["fps"]), "n": len(fid), "human_leg_len": 0.8, "_vis_info": ""}
    m.solve_arrays = solve_arrays
    return m


def _with_fake_solve(fn):
    def wrapped():
        real = sys.modules.get("mocap.solve")
        sys.modules["mocap.solve"] = _fake_solve_module()
        try:
            fn(sys.modules["mocap.solve"])
        finally:
            if real is None:
                sys.modules.pop("mocap.solve", None)
            else:
                sys.modules["mocap.solve"] = real
    wrapped.__name__ = fn.__name__
    return wrapped


@_with_fake_solve
def test_offline_solver_reproduces_the_reference(fake):
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    take, t = replay.replay(replay.OfflineSolver(), trk, None, clock=clock)
    ref = fake.solve_arrays(trk)
    assert np.array_equal(take["joints"], ref["joints"]) and np.array_equal(take["root"], ref["root"])
    assert t["coverage"] == 1.0 and t["lat_max"] >= 2.9 and "_vis_info" not in take


@_with_fake_solve
def test_window_solver_stitches_root_across_windows(fake):
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)
    take, t = replay.replay(replay.WindowSolver(window_s=1.5, lag=2, min_s=1.0), trk, None, clock=clock)
    # first commit once 10 frames are in, lagging 2 -> frame 7; windows are 15 frames
    # (source frame ids step by 3 at 30 -> 10 fps)
    assert fake.calls[0] == (0, 27)
    assert max((b - a) // 3 + 1 for a, b in fake.calls) == 15
    ids = take["joints"][:, 0, 0] / 3
    assert ids[7] == 7 and (ids[:7] == 7).all() and np.array_equal(ids[7:], np.arange(7, 30))
    # root continues smoothly although every window measures from its own first frame
    assert np.allclose(np.diff(take["root"][7:, 0]), 0.3)
    assert abs(t["coverage"] - 23 / 30) < 1e-9


@_with_fake_solve
def test_window_solver_maps_dropped_frames_to_stream_indices(fake):
    clock = FakeClock()
    trk, _s, _src = replay.resample(fake_track(), None, 10.0)

    class Slow(replay.WindowSolver):
        def push(self, k, frame, sam_frame):
            clock.t += 0.15
            return super().push(k, frame, sam_frame)
    take, t = replay.replay(Slow(window_s=4, lag=0, min_s=0.2), trk, None, clock=clock)
    assert t["pushed"] < 30
    ids = take["joints"][:, 0, 0] / 3
    assert (ids <= np.arange(30)).all()                     # never shows a frame from the future
    assert np.allclose(take["root"][:, 0], 0.3 * ids - 0.3 * ids[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
