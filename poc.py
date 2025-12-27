#!/usr/bin/env python3
"""
Phase 1: Proof of concept - verify we can detect M2 and K1 tidal peaks.

This script fetches 1 month of data and runs a basic FFT to confirm
we can see the major tidal frequencies.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from fetch_data import fetch_one_month
from analyze import analyze_fft, TIDAL_CONSTITUENTS


def main():
    print("=" * 60)
    print("Phase 1: Proof of Concept - Tidal FFT Analysis")
    print("=" * 60)

    # Fetch one month of data
    print("\n1. Fetching one month of tide data from San Francisco...")
    df = fetch_one_month(year=2023, month=10)
    print(f"   Got {len(df)} hourly readings")

    # Run FFT
    print("\n2. Running FFT analysis...")
    heights = np.asarray(df["height"].values, dtype=np.float64)
    result = analyze_fft(heights, sample_interval_hours=1.0, window="hann")

    print(f"   Duration: {result.duration_days:.1f} days")
    print(f"   Frequency resolution: {result.frequency_resolution:.4f} cycles/day")

    # Find the M2 and K1 peaks
    m2 = next(tc for tc in TIDAL_CONSTITUENTS if tc.name == "M2")
    k1 = next(tc for tc in TIDAL_CONSTITUENTS if tc.name == "K1")
    s2 = next(tc for tc in TIDAL_CONSTITUENTS if tc.name == "S2")
    o1 = next(tc for tc in TIDAL_CONSTITUENTS if tc.name == "O1")

    print("\n3. Checking for expected tidal peaks...")
    for tc in [m2, s2, k1, o1]:
        expected_freq = tc.frequency_cpd
        idx = np.argmin(np.abs(result.frequencies - expected_freq))
        observed_freq = result.frequencies[idx]
        amplitude = result.amplitude[idx]

        print(f"\n   {tc.name} ({tc.description}):")
        print(f"     Expected frequency: {expected_freq:.4f} cycles/day ({tc.period_hours:.2f} hr)")
        print(f"     Observed frequency: {observed_freq:.4f} cycles/day")
        print(f"     Amplitude: {amplitude:.4f} m")

    # Create a simple plot
    print("\n4. Creating spectrum plot...")
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot spectrum
    mask = result.frequencies <= 2.5
    ax.semilogy(result.frequencies[mask], result.power[mask], "b-", linewidth=0.8)

    # Mark the key constituents
    for tc, color in [(m2, "red"), (s2, "orange"), (k1, "green"), (o1, "blue")]:
        ax.axvline(tc.frequency_cpd, color=color, alpha=0.7, linestyle="--", linewidth=2)
        ax.text(
            tc.frequency_cpd + 0.02,
            ax.get_ylim()[1] * 0.3,
            tc.name,
            color=color,
            fontsize=12,
            fontweight="bold",
        )

    ax.set_xlabel("Frequency (cycles/day)", fontsize=12)
    ax.set_ylabel("Power (m²)", fontsize=12)
    ax.set_title("Tide Power Spectrum - San Francisco (October 2023)", fontsize=14)
    ax.grid(True, alpha=0.3)

    # Add legend
    ax.text(
        0.02,
        0.98,
        "Red: M2 (lunar semidiurnal)\n"
        "Orange: S2 (solar semidiurnal)\n"
        "Green: K1 (lunisolar diurnal)\n"
        "Blue: O1 (lunar diurnal)",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    output_path = Path("plots/poc_spectrum.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"   Saved: {output_path}")

    # Success criteria
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    # Check if we have significant peaks at M2 and K1
    m2_idx = np.argmin(np.abs(result.frequencies - m2.frequency_cpd))
    k1_idx = np.argmin(np.abs(result.frequencies - k1.frequency_cpd))

    m2_amp = result.amplitude[m2_idx]
    k1_amp = result.amplitude[k1_idx]
    mean_amp = np.mean(result.amplitude)

    m2_snr = m2_amp / mean_amp
    k1_snr = k1_amp / mean_amp

    print(f"\nM2 peak signal-to-noise ratio: {m2_snr:.1f}x")
    print(f"K1 peak signal-to-noise ratio: {k1_snr:.1f}x")

    if m2_snr > 10 and k1_snr > 5:
        print("\n✓ SUCCESS: Clear M2 and K1 peaks detected!")
        print("  The Fourier transform successfully reveals tidal constituents.")
    else:
        print("\n✗ WARNING: Peaks may not be clearly visible.")
        print("  This could indicate data issues or insufficient duration.")

    plt.close()


if __name__ == "__main__":
    main()
