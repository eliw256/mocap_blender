"""Quick numeric health check of a take: biggest frame-to-frame jumps."""
import sys
import numpy as np
from mocap.filters import quat_angle
for path in sys.argv[1:]:
    t = np.load(path)
    step = lambda q: np.degrees(quat_angle(q[1:], q[:-1]))
    j = t["joints"]
    yaw = lambda a, b: np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(*(j[:, a] - j[:, b])[:, [1, 0]].T)))))
    hl, hr = step(t["hand_quat"][:, 0]), step(t["hand_quat"][:, 1])
    g = np.abs(np.diff(t["gaze"], axis=0))
    print(f"{path.split('/')[-1]:22s} hand L/R max {hl.max():5.1f}/{hr.max():5.1f} deg/frame | "
          f"head {step(t['head_quat']).max():4.1f} | hipline {yaw(23, 24).max():5.1f} shoulders {yaw(11, 12).max():5.1f} | "
          f"gaze max step {g.max():.2f} range {np.abs(t['gaze']).max():.2f}")
