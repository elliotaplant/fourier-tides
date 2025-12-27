#!/usr/bin/env python3
"""
Visualization functions for tide FFT analysis.

Creates publication-quality plots showing:
- Power spectrum with labeled tidal constituents
- Time-domain tide data
- Comparison of expected vs observed frequencies
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

from analyze import FFTResult, TIDAL_CONSTITUENTS, TidalConstituent


def plot_spectrum(
    result: FFTResult,
    output_path: Path | None = None,
    max_freq: float = 2.5,
    log_scale: bool = True,
    show_constituents: bool = True,
    title: str = "Tide Power Spectrum - San Francisco",
) -> plt.Figure:
    """
    Plot the power spectrum with tidal constituent labels.

    Args:
        result: FFT analysis result
        output_path: Save figure to this path
        max_freq: Maximum frequency to display (cycles/day)
        log_scale: Use log scale for y-axis
        show_constituents: Show vertical lines for known constituents
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot spectrum
    mask = result.frequencies <= max_freq
    freqs = result.frequencies[mask]
    power = result.power[mask]

    ax.plot(freqs, power, "b-", linewidth=0.8, alpha=0.8)

    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(bottom=power[power > 0].min() * 0.5)

    # Add constituent labels
    if show_constituents:
        # Filter to constituents in our frequency range
        visible = [tc for tc in TIDAL_CONSTITUENTS if tc.frequency_cpd <= max_freq]

        colors = {
            "semidiurnal": "#e41a1c",  # red
            "diurnal": "#377eb8",  # blue
            "long": "#4daf4a",  # green
        }

        for tc in visible:
            freq = tc.frequency_cpd

            # Determine category
            if tc.period_hours < 15:
                cat = "semidiurnal"
            elif tc.period_hours < 30:
                cat = "diurnal"
            else:
                cat = "long"

            color = colors[cat]

            # Find actual power at this frequency
            idx = np.argmin(np.abs(result.frequencies - freq))
            y_pos = result.power[idx]

            ax.axvline(freq, color=color, alpha=0.3, linewidth=1, linestyle="--")

            # Add label above the line
            ax.annotate(
                tc.name,
                xy=(freq, y_pos),
                xytext=(freq, y_pos * 2 if log_scale else y_pos + 0.01),
                fontsize=9,
                ha="center",
                color=color,
                fontweight="bold",
            )

    ax.set_xlabel("Frequency (cycles/day)", fontsize=12)
    ax.set_ylabel("Power (m²)", fontsize=12)
    ax.set_title(title, fontsize=14)

    # Add frequency resolution annotation
    ax.text(
        0.02,
        0.98,
        f"Duration: {result.duration_days:.0f} days\n"
        f"Freq resolution: {result.frequency_resolution:.4f} cpd",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig


def plot_full_spectrum(
    result: FFTResult,
    output_path: Path | None = None,
) -> plt.Figure:
    """
    Plot the full spectrum showing low-frequency components.

    Shows annual, semi-annual, and monthly signals.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Top: Semidiurnal and diurnal (0-2.5 cpd)
    ax1 = axes[0]
    mask = result.frequencies <= 2.5
    ax1.semilogy(result.frequencies[mask], result.power[mask], "b-", linewidth=0.8)
    ax1.set_xlabel("Frequency (cycles/day)")
    ax1.set_ylabel("Power (m²)")
    ax1.set_title("High Frequency: Semidiurnal & Diurnal Tides")

    # Mark key constituents
    for tc in TIDAL_CONSTITUENTS:
        if tc.frequency_cpd <= 2.5 and tc.frequency_cpd > 0.5:
            ax1.axvline(tc.frequency_cpd, color="red", alpha=0.3, linestyle="--")
            ax1.text(tc.frequency_cpd, ax1.get_ylim()[1] * 0.5, tc.name, fontsize=8, ha="center")

    # Bottom: Low frequency (0-0.15 cpd, i.e., periods > 7 days)
    ax2 = axes[1]
    mask = result.frequencies <= 0.15
    ax2.semilogy(result.frequencies[mask], result.power[mask], "g-", linewidth=0.8)
    ax2.set_xlabel("Frequency (cycles/day)")
    ax2.set_ylabel("Power (m²)")
    ax2.set_title("Low Frequency: Fortnightly, Monthly, Annual Signals")

    # Mark low-frequency constituents
    for tc in TIDAL_CONSTITUENTS:
        freq = tc.frequency_cpd
        if freq <= 0.15 and freq > 0:
            ax2.axvline(freq, color="green", alpha=0.3, linestyle="--")
            period_days = tc.period_hours / 24
            ax2.text(
                freq,
                ax2.get_ylim()[1] * 0.3,
                f"{tc.name}\n({period_days:.0f}d)",
                fontsize=8,
                ha="center",
            )

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig


def plot_time_series(
    df: pd.DataFrame,
    output_path: Path | None = None,
    days: int = 14,
) -> plt.Figure:
    """
    Plot time-domain tide data showing the raw signal.

    Args:
        df: DataFrame with datetime index and height column
        output_path: Save figure to this path
        days: Number of days to show (from the end of the data)
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # Subsample for different time scales
    end = df.index[-1]

    # 1. Few days - shows semidiurnal pattern
    start_short = end - pd.Timedelta(days=days)
    df_short = df[df.index >= start_short]

    axes[0].plot(df_short.index, df_short["height"], "b-", linewidth=0.8)
    axes[0].set_ylabel("Height (m)")
    axes[0].set_title(f"Last {days} Days - Semidiurnal Pattern Visible")
    axes[0].grid(True, alpha=0.3)

    # 2. One month - shows spring/neap cycle
    start_month = end - pd.Timedelta(days=30)
    df_month = df[df.index >= start_month]

    axes[1].plot(df_month.index, df_month["height"], "b-", linewidth=0.5)
    axes[1].set_ylabel("Height (m)")
    axes[1].set_title("Last Month - Spring/Neap Cycle (~14 days)")
    axes[1].grid(True, alpha=0.3)

    # 3. Full record - shows seasonal variation
    # Resample to daily for cleaner plot
    df_daily = df.resample("D").mean()
    axes[2].plot(df_daily.index, df_daily["height"], "b-", linewidth=0.5)
    axes[2].set_ylabel("Height (m)")
    axes[2].set_xlabel("Date")
    axes[2].set_title(f"Full Record ({len(df) / 24 / 365:.1f} years) - Seasonal & Long-term Trends")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig


def plot_constituent_comparison(
    result: FFTResult,
    output_path: Path | None = None,
) -> plt.Figure:
    """
    Create a bar chart comparing expected vs observed frequencies and amplitudes.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Focus on the main constituents
    main_constituents = ["M2", "S2", "N2", "K1", "O1", "P1", "M4"]
    constituents = [tc for tc in TIDAL_CONSTITUENTS if tc.name in main_constituents]

    names = []
    expected_freqs = []
    observed_freqs = []
    amplitudes = []

    for tc in constituents:
        # Find the peak closest to the expected frequency
        freq = tc.frequency_cpd
        idx = np.argmin(np.abs(result.frequencies - freq))
        observed_freq = result.frequencies[idx]
        amp = result.amplitude[idx]

        names.append(tc.name)
        expected_freqs.append(freq)
        observed_freqs.append(observed_freq)
        amplitudes.append(amp)

    x = np.arange(len(names))
    width = 0.35

    # Plot amplitudes as bars
    bars = ax.bar(x, amplitudes, width, label="Amplitude")

    ax.set_ylabel("Amplitude (m)")
    ax.set_title("Tidal Constituent Amplitudes")
    ax.set_xticks(x)
    ax.set_xticklabels(names)

    # Add frequency comparison as text
    for i, (name, exp_f, obs_f, amp) in enumerate(
        zip(names, expected_freqs, observed_freqs, amplitudes)
    ):
        freq_diff = (obs_f - exp_f) * 24 * 60  # difference in minutes
        ax.text(
            i,
            amp + 0.01,
            f"Δf: {freq_diff:+.1f} min",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig


def create_all_plots(
    df: pd.DataFrame,
    result: FFTResult,
    output_dir: Path = Path("plots"),
) -> None:
    """Generate all visualization plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating plots...")

    plot_spectrum(result, output_dir / "spectrum.png")
    plot_full_spectrum(result, output_dir / "spectrum_full.png")
    plot_time_series(df, output_dir / "time_series.png")
    plot_constituent_comparison(result, output_dir / "constituents.png")

    print(f"All plots saved to {output_dir}/")


if __name__ == "__main__":
    from analyze import analyze_from_dataframe
    import argparse

    parser = argparse.ArgumentParser(description="Visualize tide FFT analysis")
    parser.add_argument("--input", type=Path, default=Path("data/sf_tides.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))

    args = parser.parse_args()

    if args.input.exists():
        print(f"Loading {args.input}...")
        df = pd.read_csv(args.input, index_col="datetime", parse_dates=True)
        result = analyze_from_dataframe(df)
        create_all_plots(df, result, args.output_dir)
    else:
        print(f"Data file not found: {args.input}")
        print("Run: python fetch_data.py first")
