#!/usr/bin/env python3
"""
FFT analysis of tide data to reveal celestial mechanics.

The Fourier transform decomposes the tide signal into its constituent
frequencies, revealing the gravitational influence of the Moon, Sun,
and their orbital characteristics.
"""

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks
from dataclasses import dataclass


@dataclass
class TidalConstituent:
    """Known tidal frequency component."""

    name: str
    period_hours: float
    description: str

    @property
    def frequency_cpd(self) -> float:
        """Frequency in cycles per day."""
        return 24.0 / self.period_hours


# Major tidal constituents (from celestial mechanics)
TIDAL_CONSTITUENTS = [
    TidalConstituent("M2", 12.4206, "Principal lunar semidiurnal"),
    TidalConstituent("S2", 12.0000, "Principal solar semidiurnal"),
    TidalConstituent("N2", 12.6583, "Larger lunar elliptic semidiurnal"),
    TidalConstituent("K2", 11.9672, "Lunisolar semidiurnal"),
    TidalConstituent("K1", 23.9345, "Lunisolar diurnal"),
    TidalConstituent("O1", 25.8193, "Principal lunar diurnal"),
    TidalConstituent("P1", 24.0659, "Principal solar diurnal"),
    TidalConstituent("Q1", 26.8684, "Larger lunar elliptic diurnal"),
    TidalConstituent("M4", 6.2103, "Shallow water overtide of M2"),
    TidalConstituent("MS4", 6.1033, "Shallow water quarter diurnal"),
    TidalConstituent("Mf", 13.6608 * 24, "Lunar fortnightly"),
    TidalConstituent("Mm", 27.5546 * 24, "Lunar monthly"),
    TidalConstituent("Ssa", 182.6211 * 24, "Solar semiannual"),
    TidalConstituent("Sa", 365.2422 * 24, "Solar annual"),
]


@dataclass
class FFTResult:
    """Results from FFT analysis."""

    frequencies: np.ndarray  # cycles per day
    power: np.ndarray  # power spectrum (magnitude squared)
    amplitude: np.ndarray  # amplitude spectrum
    sample_rate_per_day: float
    duration_days: float
    frequency_resolution: float  # cycles per day


def analyze_fft(
    heights: np.ndarray,
    sample_interval_hours: float = 1.0,
    window: str = "hann",
) -> FFTResult:
    """
    Perform FFT analysis on tide height data.

    Args:
        heights: Array of tide heights (should be evenly spaced)
        sample_interval_hours: Time between samples in hours
        window: Window function ('hann', 'none')

    Returns:
        FFTResult with frequencies and power spectrum
    """
    n = len(heights)

    # Remove mean (DC component)
    heights = heights - np.nanmean(heights)

    # Handle NaN values by interpolation
    nans = np.isnan(heights)
    if nans.any():
        x = np.arange(n)
        heights = np.interp(x, x[~nans], heights[~nans])

    # Apply window function
    if window == "hann":
        w = np.hanning(n)
        heights = heights * w
        # Correct for window power loss
        window_correction = np.sqrt(8 / 3)  # Hann window
    else:
        window_correction = 1.0

    # Compute FFT
    fft_result = rfft(heights)
    amplitude = np.abs(fft_result) * (2 / n) * window_correction
    power = amplitude**2

    # Compute frequencies in cycles per day
    sample_rate_per_day = 24.0 / sample_interval_hours
    frequencies = rfftfreq(n, d=1 / sample_rate_per_day)

    duration_days = n * sample_interval_hours / 24.0
    frequency_resolution = 1.0 / duration_days

    return FFTResult(
        frequencies=frequencies,
        power=power,
        amplitude=amplitude,
        sample_rate_per_day=sample_rate_per_day,
        duration_days=duration_days,
        frequency_resolution=frequency_resolution,
    )


def find_spectral_peaks(
    result: FFTResult,
    height_threshold: float = 0.01,
    prominence: float = 0.005,
) -> list[tuple[float, float, str | None]]:
    """
    Find peaks in the power spectrum and match to known constituents.

    Returns:
        List of (frequency_cpd, amplitude, constituent_name) tuples
    """
    peaks, _ = find_peaks(
        result.amplitude,
        height=height_threshold,
        prominence=prominence,
    )

    matches = []
    for peak_idx in peaks:
        freq = result.frequencies[peak_idx]
        amp = result.amplitude[peak_idx]

        # Find closest tidal constituent
        match_name = None
        min_diff = float("inf")
        for tc in TIDAL_CONSTITUENTS:
            diff = abs(freq - tc.frequency_cpd)
            if diff < min_diff and diff < result.frequency_resolution * 2:
                min_diff = diff
                match_name = tc.name

        matches.append((freq, amp, match_name))

    return sorted(matches, key=lambda x: x[1], reverse=True)


def analyze_from_dataframe(df: pd.DataFrame, window: str = "hann") -> FFTResult:
    """
    Analyze tide data from a DataFrame with datetime index.

    Handles missing data by resampling to hourly and interpolating.
    """
    # Resample to exactly hourly to ensure even spacing
    df_hourly = df.resample("h").mean()

    # Interpolate gaps (limit to reasonable gap size)
    df_hourly = df_hourly.interpolate(method="linear", limit=6)

    # Drop remaining NaN (gaps too large)
    df_hourly = df_hourly.dropna()

    heights = np.asarray(df_hourly["height"].values, dtype=np.float64)
    return analyze_fft(heights, sample_interval_hours=1.0, window=window)


def print_analysis_summary(result: FFTResult, peaks: list) -> None:
    """Print a summary of the FFT analysis."""
    print("=" * 60)
    print("FFT Analysis Summary")
    print("=" * 60)
    print(f"Duration: {result.duration_days:.1f} days")
    print(f"Sample rate: {result.sample_rate_per_day:.0f} samples/day")
    print(f"Frequency resolution: {result.frequency_resolution:.6f} cycles/day")
    print(f"  (period resolution at M2: ~{12.4206 * result.frequency_resolution * 60:.1f} min)")
    print()
    print("Top spectral peaks:")
    print("-" * 60)
    print(f"{'Freq (cpd)':<12} {'Period (hr)':<12} {'Amplitude (m)':<14} {'Match':<8}")
    print("-" * 60)

    for freq, amp, match in peaks[:15]:
        period_hr = 24.0 / freq if freq > 0 else float("inf")
        match_str = match if match else "?"
        print(f"{freq:<12.4f} {period_hr:<12.2f} {amp:<14.4f} {match_str:<8}")


if __name__ == "__main__":
    # Quick test with sample data
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Analyze tide data with FFT")
    parser.add_argument("--input", type=Path, default=Path("data/sf_tides.csv"))
    parser.add_argument("--no-window", action="store_true", help="Don't apply Hann window")

    args = parser.parse_args()

    if args.input.exists():
        print(f"Loading {args.input}...")
        df = pd.read_csv(args.input, index_col="datetime", parse_dates=True)
        window = "none" if args.no_window else "hann"
        result = analyze_from_dataframe(df, window=window)
        peaks = find_spectral_peaks(result)
        print_analysis_summary(result, peaks)
    else:
        print(f"Data file not found: {args.input}")
        print("Run: python fetch_data.py --test")
