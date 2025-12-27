#!/usr/bin/env python3
"""
Fetch tide data from NOAA CO-OPS API.

NOAA limits requests to 1 year at a time, so we need to make multiple
requests for multi-year data.

Station: San Francisco (9414290) - one of the longest continuous records
Product: hourly_height (verified hourly observations)
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import time

STATION_ID = "9414290"  # San Francisco
BASE_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def fetch_tide_data(
    start_date: str,
    end_date: str,
    station: str = STATION_ID,
) -> pd.DataFrame:
    """
    Fetch hourly tide height data from NOAA CO-OPS API.

    Args:
        start_date: YYYYMMDD format
        end_date: YYYYMMDD format
        station: NOAA station ID

    Returns:
        DataFrame with datetime index and height column
    """
    params = {
        "begin_date": start_date,
        "end_date": end_date,
        "station": station,
        "product": "hourly_height",
        "datum": "MLLW",  # Mean Lower Low Water
        "time_zone": "gmt",
        "units": "metric",
        "format": "json",
    }

    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        raise ValueError(f"NOAA API error: {data['error']['message']}")

    if "data" not in data:
        raise ValueError(f"No data in response: {data}")

    records = data["data"]

    df = pd.DataFrame(records)
    df["datetime"] = pd.to_datetime(df["t"])
    df["height"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.set_index("datetime")[["height"]]

    return df


def fetch_multi_year(
    start_year: int,
    end_year: int,
    station: str = STATION_ID,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Fetch multiple years of data, handling NOAA's 1-year limit.

    Args:
        start_year: First year to fetch
        end_year: Last year to fetch (inclusive)
        station: NOAA station ID
        output_path: If provided, save to this path

    Returns:
        Combined DataFrame with all years
    """
    all_data = []

    for year in range(start_year, end_year + 1):
        print(f"Fetching {year}...")

        start = f"{year}0101"
        end = f"{year}1231"

        try:
            df = fetch_tide_data(start, end, station)
            all_data.append(df)
            print(f"  Got {len(df)} records")
        except Exception as e:
            print(f"  Error: {e}")

        # Be nice to the API
        time.sleep(1)

    if not all_data:
        raise ValueError("No data fetched")

    combined = pd.concat(all_data)
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]

    if output_path:
        combined.to_csv(output_path)
        print(f"Saved {len(combined)} records to {output_path}")

    return combined


def fetch_one_month(year: int = 2023, month: int = 10) -> pd.DataFrame:
    """Quick fetch for testing - one month of data."""
    start = f"{year}{month:02d}01"

    # Calculate end of month
    if month == 12:
        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end_date = datetime(year, month + 1, 1) - timedelta(days=1)
    end = end_date.strftime("%Y%m%d")

    return fetch_tide_data(start, end)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch NOAA tide data")
    parser.add_argument("--start-year", type=int, default=2014)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--output", type=Path, default=Path("data/sf_tides.csv"))
    parser.add_argument("--test", action="store_true", help="Fetch just one month")

    args = parser.parse_args()

    if args.test:
        print("Fetching one month for testing...")
        df = fetch_one_month()
        print(f"Got {len(df)} records")
        print(df.head())
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df = fetch_multi_year(args.start_year, args.end_year, output_path=args.output)
