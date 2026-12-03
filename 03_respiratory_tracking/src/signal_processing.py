"""Timestamp-aware preprocessing for shoulder-position signals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, detrend, sosfiltfilt

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class PreprocessingResult:
    """Uniformly sampled raw and processed signals for P0, P1, and P2."""

    source_timestamps: NDArray[np.float64]
    source_signal: NDArray[np.float64]
    timestamps: NDArray[np.float64]
    p0: NDArray[np.float64]
    p1: NDArray[np.float64]
    p2: NDArray[np.float64] | None
    sample_rate_hz: float
    input_sample_rate_hz: float
    edge_samples: int | None
    p2_status: str


def preprocess_signal(
    timestamps_seconds: Sequence[float],
    signal: Sequence[float | None],
    *,
    target_sample_rate_hz: float = 10.0,
    max_gap_seconds: float = 0.5,
    low_cut_hz: float = 0.1,
    high_cut_hz: float = 0.7,
    filter_order: int = 2,
    p1_window_seconds: float = 0.5,
    p2_window_seconds: float = 0.3,
) -> PreprocessingResult:
    """Resample irregular observations and compare raw, P1, and P2 signals.

    Timestamps are Unix seconds or another consistently increasing second-based
    clock. Missing/non-finite observations are excluded. Interpolation is
    limited to short gaps; longer gaps remain NaN and are filtered as separate
    segments instead of being filled with invented shoulder positions.

    P0 is the resampled raw signal. P1 removes a linear trend and applies a
    moving average. P2 removes a linear trend, applies a Butterworth band-pass,
    and smooths lightly. P2 is unavailable for short segments; its first and
    last one-low-cutoff-period are marked NaN to exclude zero-phase filter edges.
    """
    times = np.asarray(timestamps_seconds, dtype=np.float64)
    values = np.asarray(signal, dtype=np.float64)
    if times.ndim != 1 or values.ndim != 1 or times.size != values.size:
        raise ValueError("timestamps_seconds and signal must be 1D and equally sized")
    if not np.isfinite(target_sample_rate_hz) or target_sample_rate_hz <= 0.0:
        raise ValueError("target_sample_rate_hz must be finite and positive")
    if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0.0:
        raise ValueError("max_gap_seconds must be finite and positive")
    if (
        not np.isfinite(low_cut_hz)
        or not np.isfinite(high_cut_hz)
        or low_cut_hz <= 0.0
        or high_cut_hz <= low_cut_hz
    ):
        raise ValueError("cutoff frequencies must satisfy 0 < low_cut_hz < high_cut_hz")
    if filter_order < 1:
        raise ValueError("filter_order must be at least 1")
    if p1_window_seconds <= 0.0 or p2_window_seconds <= 0.0:
        raise ValueError("smoothing windows must be positive")

    valid = np.isfinite(times) & np.isfinite(values)
    source_times = times[valid]
    source_values = values[valid]
    if source_times.size < 2:
        raise ValueError("at least two finite timestamp/signal pairs are required")

    order = np.argsort(source_times, kind="stable")
    source_times = source_times[order]
    source_values = source_values[order]
    unique_times, inverse, counts = np.unique(
        source_times, return_inverse=True, return_counts=True
    )
    if unique_times.size < 2:
        raise ValueError("at least two distinct timestamps are required")
    averaged_values = np.bincount(inverse, weights=source_values) / counts
    intervals = np.diff(unique_times)
    if np.any(intervals <= 0.0):
        raise ValueError("timestamps must have positive intervals after deduplication")

    input_rate = float(1.0 / np.median(intervals))
    sample_rate = float(min(target_sample_rate_hz, input_rate))
    step = 1.0 / sample_rate
    relative_times = unique_times - unique_times[0]
    sample_count = int(np.floor(relative_times[-1] * sample_rate)) + 1
    relative_grid = np.arange(sample_count, dtype=np.float64) * step
    uniform_times = unique_times[0] + relative_grid

    raw = np.full(sample_count, np.nan, dtype=np.float64)
    for index, interval in enumerate(intervals):
        if interval <= max_gap_seconds:
            start = int(np.searchsorted(relative_grid, relative_times[index], side="left"))
            stop = int(
                np.searchsorted(relative_grid, relative_times[index + 1], side="right")
            )
            if stop > start:
                raw[start:stop] = np.interp(
                    relative_grid[start:stop],
                    relative_times[index : index + 2],
                    averaged_values[index : index + 2],
                )

    for source_time, source_value in zip(relative_times, averaged_values):
        nearest = int(round(source_time * sample_rate))
        if 0 <= nearest < sample_count and np.isnan(raw[nearest]):
            raw[nearest] = source_value

    p1 = np.full(sample_count, np.nan, dtype=np.float64)
    p2: NDArray[np.float64] | None = None
    edge_samples: int | None = None
    p2_status = ""
    nyquist = sample_rate / 2.0

    if high_cut_hz >= nyquist:
        p2_status = (
            f"P2 unavailable: {sample_rate:.3f} Hz sample rate has "
            f"{nyquist:.3f} Hz Nyquist frequency; it must exceed "
            f"{high_cut_hz:.3f} Hz."
        )
    else:
        sos = butter(
            filter_order,
            [low_cut_hz, high_cut_hz],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        pad_samples = 3 * (
            2 * len(sos)
            + 1
            - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
        )
        edge_samples = max(
            int(pad_samples),
            int(np.ceil(sample_rate / low_cut_hz)),
        )
        p2 = np.full(sample_count, np.nan, dtype=np.float64)

    segments = _finite_segments(raw)
    p2_segments = 0
    minimum_p2_samples = (
        4 * edge_samples if edge_samples is not None else None
    )
    for start, stop in segments:
        segment = raw[start:stop]
        if segment.size < 2:
            continue

        detrended = detrend(segment, type="linear")
        p1[start:stop] = _moving_average(
            detrended,
            _window_samples(p1_window_seconds, sample_rate, segment.size),
        )

        if (
            p2 is None
            or edge_samples is None
            or minimum_p2_samples is None
            or segment.size < minimum_p2_samples
        ):
            continue

        filtered = sosfiltfilt(
            sos,
            detrended,
            padlen=int(pad_samples),
        )
        filtered = _moving_average(
            filtered,
            _window_samples(p2_window_seconds, sample_rate, segment.size),
        )
        filtered[:edge_samples] = np.nan
        filtered[-edge_samples:] = np.nan
        p2[start:stop] = filtered
        p2_segments += 1

    if p2 is not None:
        if p2_segments:
            p2_status = (
                f"P2 ready; {edge_samples / sample_rate:.1f} s at each segment "
                "edge is excluded from analysis."
            )
        else:
            required_seconds = (minimum_p2_samples or 0) / sample_rate
            p2_status = (
                "P2 unavailable: no uninterrupted segment is long enough. "
                f"Each segment needs at least {required_seconds:.1f} s."
            )

    return PreprocessingResult(
        source_timestamps=source_times,
        source_signal=source_values,
        timestamps=uniform_times,
        p0=raw,
        p1=p1,
        p2=p2,
        sample_rate_hz=sample_rate,
        input_sample_rate_hz=input_rate,
        edge_samples=edge_samples,
        p2_status=p2_status,
    )


def plot_preprocessing_comparison(
    result: PreprocessingResult,
    output_path: str | Path | None = None,
    *,
    title: str = "Shoulder signal preprocessing comparison",
) -> Figure:
    """Plot P0/P1/P2 and optionally save the figure to a file."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    origin = result.source_timestamps[0]
    source_seconds = result.source_timestamps - origin
    sample_seconds = result.timestamps - origin

    axes[0].plot(sample_seconds, result.p0, color="#d97706", linewidth=1.2)
    axes[0].scatter(
        source_seconds,
        result.source_signal,
        color="#374151",
        s=10,
        alpha=0.4,
        label="Observed samples",
    )
    axes[0].set_title("P0 — raw signal (uniformly resampled)")
    axes[0].legend(loc="upper right")

    axes[1].plot(sample_seconds, result.p1, color="#2563eb", linewidth=1.3)
    axes[1].set_title("P1 — linear detrending + moving average")

    if result.p2 is None:
        axes[2].text(
            0.5,
            0.5,
            result.p2_status,
            ha="center",
            va="center",
            transform=axes[2].transAxes,
            wrap=True,
        )
    else:
        axes[2].plot(sample_seconds, result.p2, color="#059669", linewidth=1.4)
        axes[2].set_title(
            "P2 — detrending + 0.1–0.7 Hz Butterworth + light smoothing"
        )
        axes[2].text(
            0.01,
            0.95,
            result.p2_status,
            ha="left",
            va="top",
            transform=axes[2].transAxes,
            fontsize=8,
        )

    for axis in axes:
        axis.set_ylabel("Signal")
        axis.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle(title)
    figure.tight_layout()
    if output_path is not None:
        figure.savefig(Path(output_path), dpi=160, bbox_inches="tight")
    return figure


def _finite_segments(values: NDArray[np.float64]) -> list[tuple[int, int]]:
    indices = np.flatnonzero(np.isfinite(values))
    if indices.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
    return [
        (int(segment[0]), int(segment[-1]) + 1)
        for segment in np.split(indices, boundaries)
    ]


def _window_samples(
    window_seconds: float, sample_rate: float, segment_size: int
) -> int:
    window = max(1, int(round(window_seconds * sample_rate)))
    if window % 2 == 0:
        window += 1
    largest_odd = segment_size if segment_size % 2 else segment_size - 1
    return min(window, max(1, largest_odd))


def _moving_average(
    values: NDArray[np.float64], window_size: int
) -> NDArray[np.float64]:
    if window_size <= 1:
        return values.copy()
    half_window = window_size // 2
    padded = np.pad(values, (half_window, half_window), mode="reflect")
    kernel = np.full(window_size, 1.0 / window_size, dtype=np.float64)
    return np.convolve(padded, kernel, mode="valid")