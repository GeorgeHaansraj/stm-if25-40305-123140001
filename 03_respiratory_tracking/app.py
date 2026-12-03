"""Live webcam dashboard for shoulder tracking and respiratory signals."""

from __future__ import annotations

import csv
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, VideoProcessorBase, webrtc_streamer

from src.respiration import RespirationEstimate, estimate_respiratory_rate
from src.signal_processing import preprocess_signal


ROOT = Path(__file__).resolve().parent
RECORDINGS_ROOT = ROOT / "recordings"
METHODS = {
    "Lucas–Kanade Optical Flow (Metode A)": "classic",
    "MediaPipe Pose Landmarker (Metode B)": "pose",
}
CSV_COLUMNS = ("timestamp_seconds", "signal")
CSV_LOCK = threading.Lock()
_RTC_CONFIGURATION = {
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
}
MAX_BUFFER_SAMPLES = 12000
MAX_PLOT_SECONDS = 30.0
MIN_CONTINUOUS_SECONDS = 60.0


@dataclass(frozen=True)
class SignalSnapshot:
    """Thread-safe copy of one browser session's live measurements."""

    samples: list[tuple[float, float | None]]
    total_frames: int
    valid_frames: int
    generation: int


class LiveSignalState:
    """Bounded sample buffer shared between one UI and its WebRTC worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, float | None]] = deque(
            maxlen=MAX_BUFFER_SAMPLES
        )
        self._generation = 0
        self._total_frames = 0
        self._valid_frames = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def append(
        self,
        timestamp_seconds: float,
        signal: float | None,
        generation: int,
    ) -> bool:
        if not math.isfinite(timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        if signal is not None and not math.isfinite(signal):
            signal = None

        with self._lock:
            if generation != self._generation:
                return False
            self._samples.append((timestamp_seconds, signal))
            self._total_frames += 1
            if signal is not None:
                self._valid_frames += 1
            return True

    def snapshot(self) -> SignalSnapshot:
        with self._lock:
            return SignalSnapshot(
                samples=list(self._samples),
                total_frames=self._total_frames,
                valid_frames=self._valid_frames,
                generation=self._generation,
            )

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._samples.clear()
            self._total_frames = 0
            self._valid_frames = 0


class CSVSignalRecorder:
    """Append signal samples to a method-specific two-column CSV."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with CSV_LOCK:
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
        with CSV_LOCK, self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow((f"{timestamp_seconds:.6f}", value))


class WebcamTrackingProcessor(VideoProcessorBase):
    """Run one tracker inside the WebRTC worker without touching Streamlit APIs."""

    def __init__(
        self, method: str, csv_path: Path, live_state: LiveSignalState
    ) -> None:
        if method not in ("classic", "pose"):
            raise ValueError(f"Unknown tracking method: {method}")
        self.method = method
        self.live_state = live_state
        self._generation = live_state.generation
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
        generation = self.live_state.generation
        if generation != self._generation:
            self._generation = generation
            if self.classic_tracker is not None:
                self.classic_tracker.reset()
            if self.pose_tracker is not None:
                self.pose_tracker.history.clear()

        image = frame.to_ndarray(format="bgr24")
        camera_timestamp = time.time()
        signal_timestamp = time.monotonic()

        if self.classic_tracker is not None:
            sample = self.classic_tracker.process_frame(
                image, timestamp=signal_timestamp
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

        self.recorder.append(camera_timestamp, signal)
        self.live_state.append(signal_timestamp, signal, self._generation)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_ended(self) -> None:
        if self.pose_tracker is not None:
            self.pose_tracker.close()


def _latest_valid_duration(samples: list[tuple[float, float | None]]) -> float:
    segment_start: float | None = None
    last_valid_timestamp: float | None = None
    for timestamp, signal in samples:
        if signal is None:
            continue
        if (
            last_valid_timestamp is None
            or timestamp - last_valid_timestamp > 0.5
            or timestamp < last_valid_timestamp
        ):
            segment_start = timestamp
        last_valid_timestamp = timestamp
    if (
        segment_start is None
        or last_valid_timestamp is None
        or samples[-1][0] - last_valid_timestamp > 0.5
    ):
        return 0.0
    return max(0.0, last_valid_timestamp - segment_start)


def _render_live_dashboard(
    live_state: LiveSignalState, is_streaming: bool, csv_path: Path
) -> None:
    snapshot = live_state.snapshot()
    samples = snapshot.samples
    sample_count = len(samples)
    latest_duration = _latest_valid_duration(samples)
    processed = None
    estimate: RespirationEstimate | None = None

    if sample_count >= 2:
        timestamps, values = zip(*samples)
        if sum(value is not None for value in values) >= 2:
            processed = preprocess_signal(timestamps, values)
            if processed.p2 is not None:
                estimate = estimate_respiratory_rate(
                    processed.timestamps, processed.p2
                )

    metric_columns = st.columns((1, 1, 1))
    with metric_columns[0]:
        with st.container(border=True):
            st.metric(
                "LAJU PERNAPASAN",
                f"{estimate.bpm:.1f} napas/menit"
                if estimate and estimate.bpm
                else "—",
                help="Estimasi eksploratif dari puncak P2; bukan alat diagnosis medis.",
            )
            st.caption(
                estimate.status
                if estimate
                else "Menunggu sinyal P2 yang cukup panjang."
            )
    with metric_columns[1]:
        with st.container(border=True):
            st.metric("FRAME DIPROSES", f"{snapshot.total_frames:,}")
            st.caption(
                f"{snapshot.valid_frames:,} frame dengan sinyal valid"
                if snapshot.total_frames
                else "Belum ada frame"
            )
    with metric_columns[2]:
        with st.container(border=True):
            st.metric("DURASI KONTINU", f"{latest_duration:.1f} dtk")
            st.caption(
                "Estimasi napas/menit menunggu cukup data kontinu dan stabil."
                if is_streaming
                else "Mulai webcam untuk mengumpulkan data."
            )

    if is_streaming:
        st.progress(
            min(latest_duration / MIN_CONTINUOUS_SECONDS, 1.0),
            text=(
                f"Pengumpulan data kontinu: {latest_duration:.1f} / "
                f"{MIN_CONTINUOUS_SECONDS:.0f} detik minimum"
            ),
        )
    elif snapshot.total_frames:
        st.info("Streaming berhenti. Data grafik tetap tersedia sampai pengukuran di-reset.")
    else:
        st.info("Mulai streaming webcam untuk melihat sinyal secara langsung.")

    st.subheader("Sinyal bahu real-time")
    if processed is None:
        st.caption("Grafik akan muncul setelah tersedia minimal dua sampel valid.")
    else:
        plot_start = max(
            float(processed.timestamps[0]),
            float(processed.timestamps[-1]) - MAX_PLOT_SECONDS,
        )
        visible = processed.timestamps >= plot_start
        chart_data: dict[str, np.ndarray] = {
            "Waktu (detik)": processed.timestamps[visible] - plot_start,
            "P0 · mentah": processed.p0[visible],
            "P1 · detrend + smoothing": processed.p1[visible],
            "P2 · band-pass": (
                processed.p2[visible]
                if processed.p2 is not None
                else np.full(int(visible.sum()), np.nan)
            ),
        }
        st.line_chart(
            pd.DataFrame(chart_data),
            x="Waktu (detik)",
            y=("P0 · mentah", "P1 · detrend + smoothing", "P2 · band-pass"),
            height=300,
            width="stretch",
        )
        st.caption(
            f"Sample rate hasil resampling: {processed.sample_rate_hz:.2f} Hz · "
            f"{processed.p2_status}"
        )
        if processed.p2 is not None and estimate is None:
            st.caption(
                "Estimasi napas/menit belum tersedia; kumpulkan sinyal P2 lebih lama."
            )

    relative_csv_path = csv_path.relative_to(ROOT)
    st.caption(
        f"Rekaman otomatis: `{relative_csv_path}` · reset hanya membersihkan "
        "buffer live, tidak menghapus riwayat CSV."
    )


def main() -> None:
    st.set_page_config(
        page_title="Respira · Respiratory Tracking",
        page_icon="🫁",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #0b1220; color: #e6edf7; }
        [data-testid="stHeader"] { background: rgba(11, 18, 32, 0.85); }
        [data-testid="stMetric"] {
            background: #121d30; border: 1px solid #263650;
            border-radius: 12px; padding: 14px 16px;
        }
        [data-testid="stMetricValue"] { color: #6ee7b7; }
        div[data-testid="stProgress"] > div > div { background-color: #34d399; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Respira")
    st.caption(
        "Pelacakan gerakan bahu dan visualisasi sinyal pernapasan secara langsung"
    )

    left, right = st.columns((3, 1))
    with left:
        selected_method = st.radio(
            "Metode tracking",
            tuple(METHODS),
            horizontal=True,
            help="Metode A melacak fitur bahu; Metode B menggunakan landmark pose.",
        )
    method = METHODS[selected_method]
    csv_path = RECORDINGS_ROOT / method / "rekaman_webcam.csv"

    states = st.session_state.setdefault("live_signal_states", {})
    if method not in states:
        states[method] = LiveSignalState()
    live_state: LiveSignalState = states[method]

    with right:
        st.write("")
        if st.button(
            "Reset pengukuran",
            key=f"reset-{method}",
            help="Menghapus buffer live sesi ini, tanpa menghapus file CSV.",
            use_container_width=True,
        ):
            live_state.reset()

    st.subheader("Kamera langsung")
    st.write(
        "Pusatkan bahu di dalam kamera, duduk tegak, dan usahakan pencahayaan "
        "cukup. Klik **START** lalu izinkan akses kamera di browser."
    )
    context = webrtc_streamer(
        key=f"shoulder-tracker-{method}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=_RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: WebcamTrackingProcessor(
            method, csv_path, live_state
        ),
        async_processing=True,
    )

    if context.state.playing:
        st.success(f"Webcam aktif · {selected_method}")
    else:
        st.info("Webcam belum aktif. Klik START pada panel kamera untuk memulai.")

    if context.state.playing:
        render_dashboard = st.fragment(run_every=1)(_render_live_dashboard)
    else:
        render_dashboard = _render_live_dashboard
    render_dashboard(live_state, context.state.playing, csv_path)

    with st.expander("Petunjuk penggunaan", expanded=True):
        st.markdown(
            """
            1. Pilih **Metode A** (Lucas–Kanade) atau **Metode B** (MediaPipe Pose).
            2. Klik **START** dan izinkan browser mengakses kamera.
            3. Posisikan bahu terlihat jelas; overlay ROI, titik fitur, atau kerangka
               akan ditampilkan pada video.
            4. Tunggu sinyal terkumpul. Grafik menampilkan P0 mentah, P1 detrend
               dan smoothing, serta P2 band-pass 0,1–0,7 Hz.
            5. Napas/menit hanya ditampilkan setelah tersedia beberapa siklus yang
               cukup stabil. Gerakan tubuh atau hasil webcam yang buruk dapat
               membuat estimasi tidak akurat; angka ini bukan diagnosis medis.
            6. Hentikan stream dengan **STOP**. CSV tetap tersimpan; tombol reset
               hanya menghapus pengukuran live saat ini.
            """
        )

    if csv_path.is_file():
        with CSV_LOCK:
            csv_data = csv_path.read_bytes()
        st.download_button(
            "Download rekaman CSV",
            data=csv_data,
            file_name=f"rekaman_{method}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
