"""Baseline mask: MediaPipe Pose's own segmentation mask (the 'full' model, as live). Runs in .venv (MediaPipe)."""
import os

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class MPMask:
    def __init__(self, model="full", gpu=False):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        dlg = BaseOptions.Delegate.GPU if gpu else BaseOptions.Delegate.CPU
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, f"pose_landmarker_{model}.task"),
                                     delegate=dlg),
            running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5, output_segmentation_masks=True))

    def __call__(self, rgb, t_ms):
        """rgb (H, W, 3) uint8 -> uint8 alpha (H, W), zeros when nobody is found."""
        import mediapipe as mp
        res = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                         int(t_ms))
        if not res.segmentation_masks:
            return np.zeros(rgb.shape[:2], np.uint8)
        return (np.clip(res.segmentation_masks[0].numpy_view(), 0, 1) * 255).astype(np.uint8)
