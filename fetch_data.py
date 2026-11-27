"""Download NASA NeoWs asteroid pages (cached to disk) and build asteroids.csv.

The API key is read from the NASA_API_KEY environment variable and is never
written to disk or printed.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.nasa.gov/neo/rest/v1/neo/browse"
PAGES = range(300)
PAGE_SIZE = 20
SLEEP_SECONDS = 1
MAX_RETRIES = 6

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / "cache"
CSV_PATH = ROOT / "asteroids.csv"

ORBIT_FIELDS = {
    "minimum_orbit_intersection": "minimum_orbit_intersection",
    "eccentricity": "eccentricity",
    "inclination": "inclination",
    "semi_major_axis": "semi_major_axis",
    "perihelion_distance": "perihelion_distance",
    "aphelion_distance": "aphelion_distance",
    "orbital_period": "orbital_period",
}


def fetch_page(session, api_key, page):
    """Fetch one page, retrying with backoff. Errors are reported without the URL,
    because the URL contains the API key."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(
                URL,
                params={"page": page, "size": PAGE_SIZE, "api_key": api_key},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                if "near_earth_objects" in data:
                    return data
                problem = "response had no near_earth_objects"
            else:
                problem = f"HTTP {resp.status_code}"
        except (requests.RequestException, ValueError) as exc:
            problem = type(exc).__name__
        wait = 60 if problem == "HTTP 429" else min(2**attempt, 60)
        print(f"  page {page}: {problem} (attempt {attempt}/{MAX_RETRIES}), waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"page {page} failed after {MAX_RETRIES} attempts")


def download():
    CACHE_DIR.mkdir(exist_ok=True)
    missing = [p for p in PAGES if not (CACHE_DIR / f"page_{p:03d}.json").exists()]
    print(f"{len(PAGES) - len(missing)} pages cached, {len(missing)} to download")
    if not missing:
        return

    api_key = os.environ.get("NASA_API_KEY")
    if not api_key:
        sys.exit("NASA_API_KEY environment variable is not set")

    with requests.Session() as session:
        for i, page in enumerate(missing):
            data = fetch_page(session, api_key, page)
            path = CACHE_DIR / f"page_{page:03d}.json"
            tmp = path.with_suffix(".tmp")
            # NASA echoes the API key inside the "links" URLs of every response,
            # so strip it before anything touches the disk.
            tmp.write_text(json.dumps(data).replace(api_key, "REDACTED"), encoding="utf-8")
            tmp.replace(path)  # atomic: a killed run never leaves a half-written page
            if (i + 1) % 25 == 0 or i + 1 == len(missing):
                print(f"  downloaded {i + 1}/{len(missing)}")
            time.sleep(SLEEP_SECONDS)


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_row(neo):
    km = neo.get("estimated_diameter", {}).get("kilometers", {})
    orbit = neo.get("orbital_data", {})

    # Closest pass and fastest pass over all recorded close approaches to Earth.
    miss, speed = [], []
    for ca in neo.get("close_approach_data", []):
        if ca.get("orbiting_body") != "Earth":
            continue
        m = to_float(ca.get("miss_distance", {}).get("astronomical"))
        v = to_float(ca.get("relative_velocity", {}).get("kilometers_per_second"))
        if m is not None:
            miss.append(m)
        if v is not None:
            speed.append(v)

    row = {
        "id": neo.get("id"),
        "name": neo.get("name"),
        "absolute_magnitude_h": to_float(neo.get("absolute_magnitude_h")),
        "diameter_km_min": to_float(km.get("estimated_diameter_min")),
        "diameter_km_max": to_float(km.get("estimated_diameter_max")),
        "closest_miss_distance_au": min(miss) if miss else None,
        "fastest_relative_velocity_km_s": max(speed) if speed else None,
    }
    for column, key in ORBIT_FIELDS.items():
        row[column] = to_float(orbit.get(key))
    row["is_potentially_hazardous"] = bool(neo.get("is_potentially_hazardous_asteroid"))
    return row


def build_csv():
    rows = []
    for page in PAGES:
        data = json.loads((CACHE_DIR / f"page_{page:03d}.json").read_text(encoding="utf-8"))
        rows.extend(build_row(neo) for neo in data["near_earth_objects"])
    df = pd.DataFrame(rows).drop_duplicates(subset="id")
    df.to_csv(CSV_PATH, index=False)
    print(f"wrote {CSV_PATH.name}: {len(df)} asteroids, {df.shape[1]} columns")
    print("missing values per column:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    download()
    build_csv()
