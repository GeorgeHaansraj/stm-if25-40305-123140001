"""Classic shoulder tracking with Lucas-Kanade optical flow."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import time

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TrackingSample:
    """One timestamped optical-flow measurement and its annotated frame."""

    timestamp: float
    vertical_displacement: float | None
    left_displacement: float | None
    right_displacement: float | None
    frame: NDArray[np.uint8]


class ClassicShoulderTracker:
    """Track textured regions around both shoulders without pose landmarks."""

    ROI_RATIOS = {
        "left": (0.16, 0.24, 0.47, 0.56),
        "right": (0.53, 0.24, 0.84, 0.56),
    }
    MAX_CORNERS = 80
    MIN_CORNERS = 12
    MIN_TRACKED_POINTS = 3
    MIN_DISTANCE = 7

    def __init__(self) -> None:
        self._previous_gray: NDArray[np.uint8] | None = None
        self._points: dict[str, NDArray[np.float32] | None] = {
            "left": None,
            "right": None,
        }
        self.history: deque[tuple[float, float | None]] = deque(maxlen=3600)

    def reset(self) -> None:
        """Clear tracking state before starting a new video stream."""
        self._previous_gray = None
        self._points = {"left": None, "right": None}
        self.history.clear()

    def process_frame(
        self, frame: NDArray[np.uint8], timestamp: float | None = None
    ) -> TrackingSample:
        """Track shoulder ROIs, annotate the frame, and store a timestamped sample.

        ``timestamp`` may be supplied by the camera pipeline; otherwise the
        current Unix timestamp is used. A missing measurement is stored as
        ``None`` rather than being treated as zero movement.
        """
        if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
            raise ValueError("frame must be a grayscale or color image")

        if frame.ndim == 2:
            gray = frame
            annotated = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            annotated = frame.copy()
        elif frame.shape[2] == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            annotated = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError("color frame must have 3 (BGR) or 4 (BGRA) channels")

        height, width = gray.shape
        if self._previous_gray is not None and self._previous_gray.shape != gray.shape:
            self.reset()

        rois = {
            name: self._pixel_roi(ratios, width, height)
            for name, ratios in self.ROI_RATIOS.items()
        }
        displacements: dict[str, float | None] = {}

        for name, roi in rois.items():
            previous_points = self._points[name]
            displacement: float | None = None
            tracked_points: NDArray[np.float32] | None = None

            if self._previous_gray is not None and previous_points is not None:
                next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._previous_gray,
                    gray,
                    previous_points,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        30,
                        0.01,
                    ),
                )
                if next_points is not None and status is not None:
                    old_xy = previous_points.reshape(-1, 2)
                    new_xy = next_points.reshape(-1, 2)
                    x1, y1, x2, y2 = roi
                    valid = status.reshape(-1).astype(bool)
                    valid &= np.isfinite(new_xy).all(axis=1)
                    valid &= (
                        (new_xy[:, 0] >= x1)
                        & (new_xy[:, 0] < x2)
                        & (new_xy[:, 1] >= y1)
                        & (new_xy[:, 1] < y2)
                    )

                    tracked_points = new_xy[valid].astype(np.float32).reshape(-1, 1, 2)
                    if int(valid.sum()) >= self.MIN_TRACKED_POINTS:
                        displacement = float(
                            np.median(new_xy[valid, 1] - old_xy[valid, 1])
                        )

            self._points[name] = self._refresh_points(gray, roi, tracked_points)
            displacements[name] = displacement
            self._draw_roi(annotated, name, roi, self._points[name])

        available = [value for value in displacements.values() if value is not None]
        movement = float(np.mean(available)) if available else None
        measured_at = time() if timestamp is None else float(timestamp)
        self._draw_measurement(annotated, movement, measured_at)

        sample = TrackingSample(
            timestamp=measured_at,
            vertical_displacement=movement,
            left_displacement=displacements["left"],
            right_displacement=displacements["right"],
            frame=annotated,
        )
        self.history.append((measured_at, movement))
        self._previous_gray = gray.copy()
        return sample

    @staticmethod
    def _pixel_roi(
        ratios: tuple[float, float, float, float], width: int, height: int
    ) -> tuple[int, int, int, int]:
        left, top, right, bottom = ratios
        x1 = max(0, min(width, int(left * width)))
        y1 = max(0, min(height, int(top * height)))
        x2 = max(x1, min(width, int(right * width)))
        y2 = max(y1, min(height, int(bottom * height)))
        return x1, y1, x2, y2

    def _refresh_points(
        self,
        gray: NDArray[np.uint8],
        roi: tuple[int, int, int, int],
        tracked_points: NDArray[np.float32] | None,
    ) -> NDArray[np.float32] | None:
        if tracked_points is None:
            tracked_points = np.empty((0, 1, 2), dtype=np.float32)

        if len(tracked_points) < self.MIN_CORNERS:
            x1, y1, x2, y2 = roi
            roi_image = gray[y1:y2, x1:x2]
            if roi_image.size:
                mask = np.full(roi_image.shape, 255, dtype=np.uint8)
                for point in tracked_points.reshape(-1, 2):
                    local = (int(round(point[0] - x1)), int(round(point[1] - y1)))
                    cv2.circle(mask, local, self.MIN_DISTANCE, 0, thickness=-1)

                additions = cv2.goodFeaturesToTrack(
                    roi_image,
                    maxCorners=self.MAX_CORNERS - len(tracked_points),
                    qualityLevel=0.01,
                    minDistance=self.MIN_DISTANCE,
                    mask=mask,
                    blockSize=7,
                    useHarrisDetector=False,
                )
                if additions is not None:
                    additions[:, 0, 0] += x1
                    additions[:, 0, 1] += y1
                    tracked_points = np.concatenate(
                        (tracked_points, additions.astype(np.float32)), axis=0
                    )

        return tracked_points if len(tracked_points) else None

    @staticmethod
    def _draw_roi(
        frame: NDArray[np.uint8],
        name: str,
        roi: tuple[int, int, int, int],
        points: NDArray[np.float32] | None,
    ) -> None:
        x1, y1, x2, y2 = roi
        color = (0, 255, 0) if name == "left" else (255, 180, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name.title()} shoulder",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        if points is not None:
            for point in points.reshape(-1, 2):
                cv2.circle(
                    frame,
                    (int(round(point[0])), int(round(point[1]))),
                    3,
                    (0, 0, 255),
                    -1,
                )

    @staticmethod
    def _draw_measurement(
        frame: NDArray[np.uint8], movement: float | None, timestamp: float
    ) -> None:
        value = "no valid tracks" if movement is None else f"{movement:+.2f} px"
        cv2.putText(
            frame,
            f"Vertical movement: {value}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Timestamp: {timestamp:.3f}",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
