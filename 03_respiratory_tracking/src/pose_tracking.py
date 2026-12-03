"""MediaPipe Pose Landmarker tracking for normalized shoulder motion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from numpy.typing import NDArray


_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "model" / "pose_landmarker_full.task"
)


@dataclass(frozen=True)
class PoseTrackingSample:
    """Pose and shoulder measurement for a single video frame."""

    timestamp_ms: int
    pose_detected: bool
    shoulders_visible: bool
    left_shoulder: tuple[float, float] | None
    right_shoulder: tuple[float, float] | None
    shoulder_midpoint: tuple[float, float] | None
    shoulder_distance: float | None
    normalized_signal: float | None
    frame: NDArray[np.uint8]


class PoseShoulderTracker:
    """Detect pose landmarks and calculate a shoulder-distance-normalized signal."""

    LEFT_SHOULDER_INDEX = 11
    RIGHT_SHOULDER_INDEX = 12

    def __init__(
        self,
        model_path: str | Path | None = None,
        visibility_threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= visibility_threshold <= 1.0:
            raise ValueError("visibility_threshold must be between 0 and 1")

        self.model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Pose Landmarker model is missing or empty: {self.model_path}"
            )

        self.visibility_threshold = visibility_threshold
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms: int | None = None
        self.history: deque[tuple[int, float | None]] = deque(maxlen=3600)

    def close(self) -> None:
        """Release the MediaPipe task resources."""
        self._landmarker.close()

    def process_frame(
        self, frame: NDArray[np.uint8], timestamp_ms: int | None = None
    ) -> PoseTrackingSample:
        """Process one BGR, BGRA, or grayscale frame in VIDEO mode.

        An optional timestamp is in milliseconds. Timestamps that repeat or go
        backwards are advanced to preserve MediaPipe's strictly increasing
        VIDEO timestamp requirement. When omitted, monotonic system time is used.
        """
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim not in (2, 3)
            or frame.dtype != np.uint8
        ):
            raise ValueError("frame must be a uint8 grayscale or color image")

        if frame.ndim == 2:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 3:
            bgr = frame.copy()
        elif frame.shape[2] == 4:
            bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError("color frame must have 3 (BGR) or 4 (BGRA) channels")

        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        measured_at = self._next_timestamp_ms(timestamp_ms)
        result = self._landmarker.detect_for_video(image, measured_at)
        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
        annotated = bgr.copy()

        left_xy: tuple[float, float] | None = None
        right_xy: tuple[float, float] | None = None
        midpoint: tuple[float, float] | None = None
        shoulder_distance: float | None = None
        signal: float | None = None

        if landmarks is not None:
            self._draw_skeleton(annotated, landmarks, width, height)
            left_xy = self._visible_pixel(
                landmarks[self.LEFT_SHOULDER_INDEX], width, height
            )
            right_xy = self._visible_pixel(
                landmarks[self.RIGHT_SHOULDER_INDEX], width, height
            )

            if left_xy is not None and right_xy is not None:
                midpoint = (
                    (left_xy[0] + right_xy[0]) / 2.0,
                    (left_xy[1] + right_xy[1]) / 2.0,
                )
                shoulder_distance = float(
                    np.hypot(right_xy[0] - left_xy[0], right_xy[1] - left_xy[1])
                )
                if shoulder_distance > 0.0:
                    signal = -midpoint[1] / shoulder_distance

        shoulders_visible = left_xy is not None and right_xy is not None
        self._draw_status(
            annotated, landmarks is not None, shoulders_visible, signal, measured_at
        )

        sample = PoseTrackingSample(
            timestamp_ms=measured_at,
            pose_detected=landmarks is not None,
            shoulders_visible=shoulders_visible,
            left_shoulder=left_xy,
            right_shoulder=right_xy,
            shoulder_midpoint=midpoint,
            shoulder_distance=shoulder_distance,
            normalized_signal=signal,
            frame=annotated,
        )
        self.history.append((measured_at, signal))
        return sample

    def _next_timestamp_ms(self, timestamp_ms: int | None) -> int:
        candidate = (
            monotonic_ns() // 1_000_000
            if timestamp_ms is None
            else int(timestamp_ms)
        )
        if candidate < 0:
            raise ValueError("timestamp_ms must be non-negative")
        if self._last_timestamp_ms is not None:
            candidate = max(candidate, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = candidate
        return candidate

    def _visible_pixel(
        self, landmark: object, width: int, height: int
    ) -> tuple[float, float] | None:
        visibility = float(getattr(landmark, "visibility", 0.0))
        x = float(getattr(landmark, "x", float("nan")))
        y = float(getattr(landmark, "y", float("nan")))
        if (
            not np.isfinite((visibility, x, y)).all()
            or visibility < self.visibility_threshold
            or not 0.0 <= x < 1.0
            or not 0.0 <= y < 1.0
        ):
            return None
        return x * width, y * height

    def _draw_skeleton(
        self, frame: NDArray[np.uint8], landmarks: list[object], width: int, height: int
    ) -> None:
        points = [
            self._visible_pixel(landmark, width, height) for landmark in landmarks
        ]
        connections = vision.PoseLandmarksConnections.POSE_LANDMARKS
        for connection in connections:
            start = points[connection.start]
            end = points[connection.end]
            if start is not None and end is not None:
                cv2.line(
                    frame,
                    (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])),
                    (255, 190, 0),
                    2,
                    cv2.LINE_AA,
                )

        for point in points:
            if point is not None:
                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    3,
                    (80, 255, 80),
                    -1,
                    cv2.LINE_AA,
                )

        for index, color, label in (
            (self.LEFT_SHOULDER_INDEX, (0, 255, 0), "L11"),
            (self.RIGHT_SHOULDER_INDEX, (0, 165, 255), "R12"),
        ):
            point = points[index]
            if point is not None:
                pixel = (int(point[0]), int(point[1]))
                cv2.circle(frame, pixel, 7, color, 2, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    label,
                    (pixel[0] + 6, pixel[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _draw_status(
        frame: NDArray[np.uint8],
        pose_detected: bool,
        shoulders_visible: bool,
        signal: float | None,
        timestamp_ms: int,
    ) -> None:
        if not pose_detected:
            status = "No pose detected"
            color = (0, 0, 255)
        elif not shoulders_visible:
            status = "Shoulders not visible"
            color = (0, 165, 255)
        elif signal is None:
            status = "Shoulder signal unavailable"
            color = (0, 165, 255)
        else:
            status = f"Shoulders visible | signal: {signal:.4f}"
            color = (0, 255, 0)

        cv2.putText(
            frame,
            status,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Timestamp: {timestamp_ms} ms",
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )