"""
Settings for the race strategy simulation.

There are no lap-time parameters here. Fuel effect, tyre wear, pit loss and
lap-to-lap noise are fitted per race by src.calibration and stored in
params/<race>.json. This file only holds the race list and the thresholds
that control how the fit is done.
"""

# Races used for calibration and validation: slug -> OpenF1 session key.
# All are 2023 Grands Prix run on dry tyres throughout.
RACES = {
    "2023_bahrain": 7953,
    "2023_saudi_arabia": 7779,
    "2023_miami": 9078,
    "2023_spain": 9102,
    "2023_hungary": 9133,
    "2023_monza": 9157,
    "2023_japan": 9173,
    "2023_austin": 9213,
    "2023_mexico_city": 9181,
    "2023_abu_dhabi": 9197,
}

# Monte Carlo
MONTE_CARLO_RUNS = 1500
RANDOM_SEED = 42

# Calibration thresholds
OUTLIER_FACTOR = 1.07            # drop laps slower than 107% of the driver's median
MIN_COMPOUND_LAPS = 40           # clean laps needed before a compound is fitted
HINGE_BREAKPOINTS = range(8, 31, 2)   # tyre ages tried as the start of faster wear
HINGE_MIN_BIC_GAIN = 10.0        # evidence needed before a hinge is kept
NEW_TYRE_LAPS = 2                # laps of a new set that get the new-tyre effect
