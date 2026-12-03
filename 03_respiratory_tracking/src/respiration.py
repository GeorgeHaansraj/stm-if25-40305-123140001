"""Conservative respiratory-rate estimation from a filtered shoulder signal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks


_MAX_SAMPLE_GAP_SECONDS = 0.5


@dataclass(frozen=True)
class RespirationEstimate:
    """Peak-interval respiratory-rate estimate and its quality status."""

    bpm: float | None
    frequency_hz: float | None
    peak_count: int
    interval_variability: float | None
    status: str


def estimate_respiratory_rate(
    timestamps_seconds: Sequence[float],
    filtered_signal: Sequence[float | None],
    *,
    min_bpm: float = 6.0,
    max_bpm: float = 42.0,
    minimum_cycles: int = 3,
    max_interval_variability: float = 0.35,
) -> RespirationEstimate:
    """Estimate BPM from consecutive peaks in the latest valid signal segment.

    At least ``minimum_cycles`` complete peak intervals are required. The
    function deliberately returns no BPM for short, missing, or irregular data
    instead of producing a success-shaped guess.
    """
    times = np.asarray(timestamps_seconds, dtype=np.float64)
    values = np.asarray(filtered_signal, dtype=np.float64)
    if times.ndim != 1 or values.ndim != 1 or times.size != values.size:
        raise ValueError("timestamps_seconds and filtered_signal must be equal 1D arrays")
    if (
        not np.isfinite(min_bpm)
        or not np.isfinite(max_bpm)
        or min_bpm <= 0.0
        or max_bpm <= min_bpm
    ):
        raise ValueError("BPM bounds must satisfy 0 < min_bpm < max_bpm")
    if minimum_cycles < 2:
        raise ValueError("minimum_cycles must be at least 2")
    if (
        not np.isfinite(max_interval_variability)
        or max_interval_variability <= 0.0
    ):
        raise ValueError("max_interval_variability must be finite and positive")

    valid = np.isfinite(times) & np.isfinite(values)
    segments = _finite_timestamp_segments(times, valid)
    if not segments:
        return _unavailable("Menunggu sinyal valid.")

    start, stop = segments[-1]
    segment_times = times[start:stop]
    segment_values = values[start:stop]
    if segment_times.size < 2:
        return _unavailable("Mengumpulkan siklus pernapasan.")

    intervals = np.diff(segment_times)
    if np.any(intervals <= 0.0):
        order = np.argsort(segment_times, kind="stable")
        segment_times = segment_times[order]
        segment_values = segment_values[order]
        unique_times, inverse, counts = np.unique(
            segment_times, return_inverse=True, return_counts=True
        )
        segment_values = np.bincount(inverse, weights=segment_values) / counts
        segment_times = unique_times
        intervals = np.diff(segment_times)
        if intervals.size == 0 or np.any(intervals <= 0.0):
            return _unavailable("Timestamp tidak memiliki interval valid.")

    sample_rate = float(1.0 / np.median(intervals))
    duration = float(segment_times[-1] - segment_times[0])
    minimum_duration = minimum_cycles * 60.0 / min_bpm
    if duration < minimum_duration:
        return _unavailable(
            f"Mengumpulkan data kontinu ({duration:.0f}/{minimum_duration:.0f} detik)."
        )

    minimum_peak_distance = max(
        1, int(np.floor(sample_rate * 60.0 / max_bpm))
    )
    prominence = max(
        float(np.std(segment_values)) * 0.15,
        float(np.finfo(np.float64).eps),
    )
    peaks, _ = find_peaks(
        segment_values,
        distance=minimum_peak_distance,
        prominence=prominence,
    )
    if peaks.size < minimum_cycles + 1:
        return RespirationEstimate(
            bpm=None,
            frequency_hz=None,
            peak_count=int(peaks.size),
            interval_variability=None,
            status="Belum cukup puncak yang konsisten.",
        )

    peak_times = segment_times[peaks].copy()
    for peak_number, peak_index in enumerate(peaks):
        if peak_index == 0 or peak_index == segment_values.size - 1:
            continue
        left_value, center_value, right_value = segment_values[
            peak_index - 1 : peak_index + 2
        ]
        curvature = left_value - 2.0 * center_value + right_value
        if curvature != 0.0:
            offset = 0.5 * (left_value - right_value) / curvature
            if abs(offset) <= 1.0:
                peak_times[peak_number] += offset / sample_rate

    periods = np.diff(peak_times)
    minimum_period = 60.0 / max_bpm
    maximum_period = 60.0 / min_bpm
    sampling_tolerance = 0.5 / sample_rate
    periods = periods[
        (periods >= minimum_period - sampling_tolerance)
        & (periods <= maximum_period + sampling_tolerance)
    ]
    if periods.size < minimum_cycles:
        return RespirationEstimate(
            bpm=None,
            frequency_hz=None,
            peak_count=int(peaks.size),
            interval_variability=None,
            status="Jarak antar-puncak belum konsisten.",
        )

    median_period = float(np.median(periods))
    median_absolute_deviation = float(np.median(np.abs(periods - median_period)))
    variability = 1.4826 * median_absolute_deviation / median_period
    if variability > max_interval_variability:
        return RespirationEstimate(
            bpm=None,
            frequency_hz=None,
            peak_count=int(peaks.size),
            interval_variability=variability,
            status="Sinyal belum cukup stabil untuk estimasi.",
        )

    bpm = float(np.clip(60.0 / median_period, min_bpm, max_bpm))
    frequency = bpm / 60.0
    return RespirationEstimate(
        bpm=bpm,
        frequency_hz=frequency,
        peak_count=int(peaks.size),
        interval_variability=variability,
        status="Estimasi berdasarkan puncak sinyal.",
    )


def _finite_timestamp_segments(
    timestamps: NDArray[np.float64], mask: NDArray[np.bool_]
) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    gaps = np.diff(timestamps[indices])
    boundaries = np.flatnonzero(
        (np.diff(indices) > 1)
        | (gaps < 0.0)
        | (gaps > _MAX_SAMPLE_GAP_SECONDS)
    ) + 1
    return [
        (int(segment[0]), int(segment[-1]) + 1)
        for segment in np.split(indices, boundaries)
    ]


def _unavailable(status: str) -> RespirationEstimate:
    return RespirationEstimate(
        bpm=None,
        frequency_hz=None,
        peak_count=0,
        interval_variability=None,
        status=status,
    )