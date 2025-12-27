# Understanding the Fourier Transform Through Tides

The ocean tides are one of nature's most beautiful examples of signal superposition. Every day, the gravitational pull of the Moon and Sun lifts billions of tons of water in a predictable dance that has been going on for billions of years. And hidden in the seemingly chaotic rise and fall of sea level is a remarkable mathematical structure that the Fourier transform can reveal.

In this post, we'll use real tide data to explore Fourier analysis—fetching 20 years of measurements from San Francisco Bay and decomposing them to discover the celestial mechanics encoded in the water levels.

## Why Tides Are the Perfect Fourier Example

Most introductions to Fourier analysis use contrived examples: a sum of sine waves, a square wave, maybe audio samples. Tides are better for several reasons:

1. **The physics is comprehensible.** Every peak in the frequency spectrum corresponds to something real: the Moon's orbit, the Earth's rotation, the Sun's gravitational pull.

2. **The signal is clean.** Unlike audio or stock prices, tides have genuine periodic components with minimal noise.

3. **The data is free and abundant.** NOAA provides decades of verified hourly measurements from tide stations around the world.

4. **The math is necessary.** You genuinely can't understand tides without Fourier analysis. There's no closed-form solution—you need to decompose the signal into its constituent frequencies.

## Getting the Data

The NOAA CO-OPS API provides historical tide data. We'll use the San Francisco station (9414290), which has one of the longest continuous records in the country.

```python
import requests
import pandas as pd

def fetch_tide_data(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch hourly tide height from NOAA."""
    url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    params = {
        "begin_date": start_date,
        "end_date": end_date,
        "station": "9414290",  # San Francisco
        "product": "hourly_height",
        "datum": "MLLW",  # Mean Lower Low Water
        "time_zone": "gmt",
        "units": "metric",
        "format": "json",
    }
    response = requests.get(url, params=params)
    data = response.json()["data"]

    df = pd.DataFrame(data)
    df["datetime"] = pd.to_datetime(df["t"])
    df["height"] = pd.to_numeric(df["v"])
    return df.set_index("datetime")[["height"]]
```

NOAA limits requests to one year at a time, so for multi-year analysis you'll need to loop and concatenate. For this analysis, I fetched 20 years of data (2004-2023): 175,320 hourly readings.

## The Raw Signal

Before doing any math, let's look at what we're working with:

![Time series at different scales](../plots/time_series.png)

Three patterns are immediately visible:

1. **Semidiurnal oscillation** (top panel): About two high tides per day, roughly 12.4 hours apart. This is the Earth rotating under the tidal bulge created by the Moon.

2. **Spring-neap cycle** (middle panel): The amplitude varies with a roughly 14-day period. This is the Moon and Sun coming into and out of alignment.

3. **Long-term variation** (bottom panel): Subtle seasonal patterns and possibly a long-term trend (sea level rise?).

## The Fourier Transform

The discrete Fourier transform (DFT) takes our time-domain samples $x[n]$ and computes the frequency-domain representation:

$$X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-i 2\pi k n / N}$$

Each $X[k]$ tells us the amplitude and phase of the sinusoidal component at frequency $f_k = k / (N \cdot \Delta t)$, where $\Delta t$ is our sampling interval (1 hour).

In practice, we use the Fast Fourier Transform (FFT), an O(N log N) algorithm. With numpy:

```python
import numpy as np
from scipy.fft import rfft, rfftfreq

def analyze_fft(heights: np.ndarray, sample_interval_hours: float = 1.0):
    """Compute FFT of tide heights."""
    n = len(heights)

    # Remove mean (DC component)
    heights = heights - np.mean(heights)

    # Apply Hann window to reduce spectral leakage
    window = np.hanning(n)
    heights = heights * window

    # Compute FFT
    fft_result = rfft(heights)
    amplitude = np.abs(fft_result) * 2 / n * np.sqrt(8/3)  # Window correction

    # Frequencies in cycles per day
    sample_rate = 24.0 / sample_interval_hours  # samples per day
    frequencies = rfftfreq(n, d=1/sample_rate)

    return frequencies, amplitude
```

The key parameters to understand:

- **Frequency resolution**: $\Delta f = 1 / T$ where $T$ is the total duration. With 20 years of data, we can resolve frequencies as close as 0.00014 cycles/day—about 6 seconds of period difference at the M2 frequency.

- **Nyquist frequency**: With hourly sampling, we can detect oscillations up to 12 cycles/day (2-hour period). This is plenty for tides.

- **Windowing**: The Hann window reduces spectral leakage—the artificial spreading of energy from sharp peaks into neighboring frequencies.

## The Power Spectrum

Here's what 20 years of San Francisco tide data looks like in the frequency domain:

![Power spectrum](../plots/spectrum.png)

The peaks practically label themselves. Let me explain what we're seeing.

## The Celestial Mechanics

### Semidiurnal Tides (~12 hours)

The dominant peak is **M2** at 1.932 cycles/day (12.42-hour period). This is the principal lunar semidiurnal tide—the signature of the Moon's gravity.

Why 12.42 hours and not exactly 12? Because the Moon is orbiting the Earth. As the Earth rotates, it takes about 24 hours for a point on the surface to face the same stars again (a sidereal day). But the Moon has moved about 13° in its orbit, so it takes an extra ~50 minutes to face the Moon again. This is the lunar day of 24.84 hours, and half of that is the M2 period of 12.42 hours.

Just to the right is **S2** at exactly 2.000 cycles/day (12.00-hour period). This is the solar semidiurnal tide. The Sun contributes about 46% of the Moon's tide-generating force. The S2 period is exactly 12 hours because a solar day is exactly 24 hours (by definition).

The interaction of M2 and S2 creates the spring-neap cycle. When they're in phase (new and full moon), we get spring tides with large tidal ranges. When they're 90° out of phase (quarter moons), we get neap tides with small ranges. The beat frequency is $|f_{M2} - f_{S2}| = 0.068$ cycles/day, corresponding to a 14.76-day period.

**N2** at 1.896 cycles/day (12.66-hour period) comes from the Moon's elliptical orbit. When the Moon is closer (perigee), its gravitational pull is stronger. The Moon's orbital eccentricity creates this modulation at the anomalistic month of 27.55 days.

### Diurnal Tides (~24 hours)

**K1** at 1.003 cycles/day (23.93-hour period) is the lunisolar diurnal tide. This arises from the declination of the Moon and Sun—when they're not directly over the equator, the two daily tidal bulges have different heights, creating a once-daily component.

**O1** at 0.930 cycles/day (25.82-hour period) is the principal lunar diurnal tide. The difference between K1 and O1 gives the lunar declinational period of 13.66 days.

### Long-Period Tides

The low-frequency part of the spectrum (bottom panel of the full spectrum plot) shows:

- **Mf**: 13.66-day lunar fortnightly tide
- **Mm**: 27.55-day lunar monthly tide
- **Ssa**: 182.6-day solar semiannual tide
- **Sa**: 365.25-day annual signal (seasonal effects)

These long-period tides have small amplitudes but are real gravitational effects. The annual signal likely also includes seasonal meteorological effects (barometric pressure, wind patterns, river discharge).

## Frequency Resolution

One of the most important concepts in Fourier analysis is frequency resolution. With a total observation time $T$, you can only distinguish frequencies that differ by at least $1/T$.

With one month of data (31 days), the frequency resolution is 0.032 cycles/day. This means M2 (1.932 cpd) and N2 (1.896 cpd) appear as a single smeared peak—they differ by only 0.036 cpd.

With 20 years of data, the resolution improves to 0.00014 cycles/day. Now we can clearly separate M2 from N2, and even resolve minor constituents like L2 (1.968 cpd) and 2N2 (1.860 cpd).

This is why tide predictions require long-term observations. NOAA's standard harmonic analysis uses 37 tidal constituents, some of which require decades of data to resolve accurately.

## The Code

The complete implementation is available at [link to repo]. Key files:

- `fetch_data.py`: Download data from NOAA API
- `analyze.py`: FFT analysis with windowing and peak detection
- `visualize.py`: Generate publication-quality plots

To reproduce this analysis:

```bash
# Fetch 20 years of data (takes ~2 minutes)
python fetch_data.py --start-year 2004 --end-year 2023

# Run analysis
python analyze.py

# Generate plots
python visualize.py
```

## What Else Could We Analyze?

The same techniques apply to any periodic phenomenon:

- **Seismic data**: Find resonant frequencies of buildings during earthquakes
- **EKG signals**: Detect heart rate variability and arrhythmias
- **Audio**: Identify notes, chords, and instruments
- **Climate data**: Find cycles in temperature, precipitation, or solar activity
- **Economic data**: (Controversial—markets are not as periodic as practitioners hope)

The key insight is that Fourier analysis isn't just a mathematical trick—it's a way of seeing structure that's invisible in the time domain.

## Further Reading

- [NOAA Harmonic Constituents](https://tidesandcurrents.noaa.gov/about_harmonic_constituents.html): Official documentation of tidal frequencies
- Cartwright, D.E. "Tides: A Scientific History" (1999): Comprehensive history of tidal science
- Press, W.H. et al. "Numerical Recipes": Chapter on FFT and spectral analysis

---

*All data from NOAA CO-OPS, San Francisco station 9414290. 175,320 hourly observations from 2004-2023.*
