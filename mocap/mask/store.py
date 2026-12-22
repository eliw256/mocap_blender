"""Per-frame mask stacks on disk: one PNG per frame inside an .npz (masks are mostly empty, PNG keeps them small).
Masks are uint8 (0..255 alpha, or 0/255 binary) at the clip's working size. Never committed: out/ only."""
import cv2
import numpy as np


class MaskWriter:
    def __init__(self, path):
        self.path, self.frames, self.data = path, [], []

    def add(self, frame_idx, mask_u8):
        ok, b = cv2.imencode(".png", np.ascontiguousarray(mask_u8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok
        self.frames.append(int(frame_idx))
        self.data.append(np.frombuffer(b.tobytes(), np.uint8))

    def close(self, **meta):
        arr = np.empty(len(self.data), object)
        arr[:] = self.data
        np.savez(self.path, frames=np.array(self.frames, np.int32), png=arr, **meta)


class MaskReader:
    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.frames = z["frames"]
        self._png = z["png"]
        self.index = {int(f): i for i, f in enumerate(self.frames)}
        self.meta = {k: z[k] for k in z.files if k not in ("frames", "png")}

    def __contains__(self, f):
        return int(f) in self.index

    def get(self, f):
        i = self.index.get(int(f))
        return None if i is None else cv2.imdecode(self._png[i], cv2.IMREAD_UNCHANGED)
