
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

debris_df = pd.read_csv("dataset.csv")
training_df = pd.read_csv("training.csv")

debris_df.columns = debris_df.columns.str.strip()
training_df.columns = training_df.columns.str.strip()

# ==========================================
# 2. MATCH NORAD IDs
# ==========================================

training_ids = training_df["id"].dropna().astype(int)

matched_df = debris_df[
    pd.to_numeric(debris_df["norad_id"], errors="coerce").isin(training_ids)
].copy()

# ==========================================
# 3. EXTRACT ECCENTRICITIES
# ==========================================

# Debris eccentricities
debris_eccen = pd.to_numeric(
    matched_df["eccentricity"], errors="coerce"
).dropna()

# Host satellite eccentricities
host_eccen = pd.to_numeric(
    training_df["eccen"], errors="coerce"
).dropna()

# ==========================================
# 4. STATISTICS FUNCTION
# ==========================================

def analyze_eccentricity(name, eccen):

    total = len(eccen)

    print("\n" + "=" * 50)
    print(f"       {name.upper()} ECCENTRICITY ANALYSIS")
    print("=" * 50)

    print(f"Valid eccentricity values: {total}")

    if total == 0:
        print("No valid eccentricity values.")
        return

    print("\n--- ECCENTRICITY STATISTICS ---")

    print(f"Mean:       {eccen.mean():.6f}")
    print(f"Median:     {eccen.median():.6f}")
    print(f"Minimum:    {eccen.min():.6f}")
    print(f"Maximum:    {eccen.max():.6f}")

    print("\n--- THRESHOLD ANALYSIS ---")

    for threshold in [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:

        count = (eccen > threshold).sum()
        percentage = count / total * 100

        print(
            f"Eccentricity > {threshold:.2f}: "
            f"{count:6d} ({percentage:6.2f}%)"
        )

    print("\n--- ECCENTRICITY DISTRIBUTION ---")

    ranges = [
        (0.00, 0.01),
        (0.01, 0.05),
        (0.05, 0.10),
        (0.10, 0.15),
        (0.15, 0.20),
        (0.20, 0.30),
        (0.30, 0.50),
        (0.50, 1.00),
    ]

    for lower, upper in ranges:

        count_range = (
            (eccen >= lower) & (eccen < upper)
        ).sum()

        percentage = count_range / total * 100

        print(
            f"{lower:.2f} - {upper:.2f}: "
            f"{count_range:6d} objects ({percentage:6.2f}%)"
        )

    above_one = (eccen >= 1.0).sum()

    if above_one:
        print(f">= 1.00: {above_one} objects")

# ==========================================
# 5. DEBRIS ANALYSIS
# ==========================================

print("\nMatched debris objects:", len(matched_df))
analyze_eccentricity("DEBRIS", debris_eccen)

# ==========================================
# 6. HOST SATELLITE ANALYSIS
# ==========================================

print("\nTotal host encounter configurations:", len(training_df))
analyze_eccentricity("HOST SATELLITE", host_eccen)

# ==========================================
# 7. SAVE MATCHED DEBRIS
# ==========================================

matched_df.to_csv("training_debris_matched.csv", index=False)

print("\nSaved matched debris to:")
print("training_debris_matched.csv")

print("\n" + "=" * 50)
print("             ANALYSIS COMPLETE")
print("=" * 50)
