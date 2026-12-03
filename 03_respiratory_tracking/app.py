"""Webcam UI for shoulder tracking with automatic CSV recording."""

from __future__ import annotations

import csv
import math
import threading
import time
from pathlib import Path

import av
import streamlit as st
from streamlit_webrtc import WebRtcMode, VideoProcessorBase, webrtc_streamer


ROOT = Path(__file__).resolve().parent
RECORDINGS_ROOT = ROOT / "recordings"
METHODS = {
    "Lucas-Kanade Optical Flow (Method A)": "classic",
    "MediaPipe Pose Landmarker (Method B)": "pose",
}
CSV_COLUMNS = ("timestamp_seconds", "signal")
_CSV_LOCK = threading.Lock()
_RTC_CONFIGURATION = {
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
}


class CSVSignalRecorder:
    """Append signal samples to a method-specific two-column CSV."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with _CSV_LOCK:
            if not self.path.exists() or self.path.stat().st_size == 0:
                with self.path.open("w", newline="", encoding="utf-8") as file:
                    csv.writer(file).writerow(CSV_COLUMNS)
            else:
                with self.path.open("r", newline="", encoding="utf-8") as file:
                    header = next(csv.reader(file), None)
                if tuple(header or ()) != CSV_COLUMNS:
                    raise ValueError(
                        f"Unexpected CSV columns in {self.path}; "
                        f"expected {CSV_COLUMNS}."
                    )

    def append(self, timestamp_seconds: float, signal: float | None) -> None:
        if not math.isfinite(timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        value = "" if signal is None or not math.isfinite(signal) else f"{signal:.8f}"
        with _CSV_LOCK, self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow((f"{timestamp_seconds:.6f}", value))


class WebcamTrackingProcessor(VideoProcessorBase):
    """Run one selected tracker inside the streamlit-webrtc video worker."""

    def __init__(self, method: str, csv_path: Path) -> None:
        if method not in ("classic", "pose"):
            raise ValueError(f"Unknown tracking method: {method}")
        self.method = method
        self.recorder = CSVSignalRecorder(csv_path)
        self.classic_tracker = None
        self.pose_tracker = None
        if method == "classic":
            from src.classic_tracking import ClassicShoulderTracker

            self.classic_tracker = ClassicShoulderTracker()
        else:
            from src.pose_tracking import PoseShoulderTracker

            self.pose_tracker = PoseShoulderTracker()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        timestamp_seconds = time.time()

        if self.classic_tracker is not None:
            sample = self.classic_tracker.process_frame(
                image, timestamp=timestamp_seconds
            )
            annotated = sample.frame
            signal = sample.vertical_displacement
        else:
            if self.pose_tracker is None:
                raise RuntimeError("The selected tracker was not initialized.")
            sample = self.pose_tracker.process_frame(
                image,
                timestamp_ms=time.monotonic_ns() // 1_000_000,
            )
            annotated = sample.frame
            signal = sample.normalized_signal

        self.recorder.append(timestamp_seconds, signal)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_ended(self) -> None:
        if self.pose_tracker is not None:
            self.pose_tracker.close()


def main() -> None:
    st.set_page_config(page_title="Respiratory Tracking", layout="wide")
    st.title("Respiratory Shoulder Tracking")
    st.write(
        "Pilih metode tracking, izinkan akses webcam, lalu mulai streaming. "
        "Setiap frame disimpan otomatis; sampel yang tidak valid memiliki kolom "
        "`signal` kosong."
    )

    selected_method = st.radio("Tracking method", tuple(METHODS), horizontal=True)
    method = METHODS[selected_method]
    csv_path = RECORDINGS_ROOT / method / "rekaman_webcam.csv"

    st.caption(
        f"CSV: `{csv_path.relative_to(ROOT)}` "
        "(data ditambahkan antar-sesi dan dipisahkan per metode)."
    )
    context = webrtc_streamer(
        key=f"shoulder-tracker-{method}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=_RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: WebcamTrackingProcessor(method, csv_path),
        async_processing=True,
    )

    if context.state.playing:
        st.success("Webcam aktif; sinyal sedang direkam ke CSV.")
    else:
        st.info("Mulai streaming untuk mengaktifkan webcam dan pencatatan CSV.")

    if csv_path.is_file():
        with _CSV_LOCK:
            csv_data = csv_path.read_bytes()
        st.download_button(
            "Download rekaman CSV",
            data=csv_data,
            file_name="rekaman_webcam.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()