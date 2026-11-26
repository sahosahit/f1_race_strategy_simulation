"""
Download the lap data for every race in src.config.RACES from OpenF1 and
store it under data/races/.

    python scripts/fetch_races.py

Races that used intermediate or wet tyres are skipped and reported, because
the lap-time model only covers dry running.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RACES
from src.openf1_loader import fetch_race, save_race


def main():
    dropped = []
    for slug in RACES:
        try:
            table = fetch_race(slug)
        except ValueError as error:
            dropped.append(slug)
            print(f"SKIPPED {slug}: {error}")
            continue
        save_race(table, slug)
        compounds = table["Compound"].value_counts().to_dict()
        print(f"{slug}: {len(table)} laps, {table['Driver'].nunique()} drivers, {compounds}")

    if dropped:
        print(f"\nNot dry, remove from RACES: {', '.join(dropped)}")


if __name__ == "__main__":
    main()
