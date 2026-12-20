
import pandas as pd
import pyarrow.parquet as pq

# =====================================================
# 1. CONFIGURATION
# =====================================================

input_file = "tle_2025.parquet"
output_file = "tle_2025_clean.csv"

batch_size = 250_000

target_cols = [
    "norad_id",
    "epoch",
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "bstar",
]

# =====================================================
# 2. OPEN PARQUET FILE
# =====================================================

print("Opening Parquet file...")

parquet_file = pq.ParquetFile(input_file)

print(f"Total rows: {parquet_file.metadata.num_rows:,}")
print(f"Batch size: {batch_size:,}")

batch_summaries = []

# =====================================================
# 3. PROCESS PARQUET IN BATCHES
# =====================================================

print("\nProcessing batches...")

for batch_number, batch in enumerate(
    parquet_file.iter_batches(
        batch_size=batch_size,
        columns=target_cols
    ),
    start=1
):

    df_chunk = batch.to_pandas(
        types_mapper=pd.ArrowDtype
    )

    # Remove missing NORAD IDs
    df_chunk = df_chunk.dropna(
        subset=["norad_id"]
    )

    # Keep latest epoch for each NORAD ID
    df_chunk = (
        df_chunk
        .sort_values(
            "epoch",
            ascending=False
        )
        .drop_duplicates(
            subset=["norad_id"],
            keep="first"
        )
    )

    batch_summaries.append(df_chunk)

    print(
        f"Batch {batch_number:,} processed | "
        f"Unique satellites: {len(df_chunk):,}"
    )

# =====================================================
# 4. COMBINE ALL BATCHES
# =====================================================

print("\nCombining batch results...")

sat_catalog = pd.concat(
    batch_summaries,
    ignore_index=True
)

print(
    f"Combined records before global deduplication: "
    f"{len(sat_catalog):,}"
)

# =====================================================
# 5. GLOBAL DEDUPLICATION
# =====================================================

print("\nRemoving duplicate NORAD IDs...")

# Sort by newest epoch first
sat_catalog = sat_catalog.sort_values(
    "epoch",
    ascending=False
)

# Keep only the newest record per satellite
sat_catalog = sat_catalog.drop_duplicates(
    subset=["norad_id"],
    keep="first"
)

# =====================================================
# 6. CLEAN NORAD IDs
# =====================================================

print("Cleaning NORAD IDs...")

# Convert NORAD IDs to integers
sat_catalog["norad_id"] = (
    sat_catalog["norad_id"].astype("int64")
)

# =====================================================
# 7. REORGANIZE SATELLITE CATALOG
# =====================================================

print("Reorganizing by NORAD ID...")

# Sort numerically from smallest to largest
sat_catalog = sat_catalog.sort_values(
    by="norad_id",
    ascending=True
)

# Reset row index
sat_catalog = sat_catalog.reset_index(
    drop=True
)

# =====================================================
# 8. FORMAT EPOCH AS UTC
# =====================================================

print("Formatting epoch timestamps...")

sat_catalog["epoch"] = (
    pd.to_datetime(
        sat_catalog["epoch"],
        utc=True
    )
    .dt.strftime("%Y-%m-%d %H:%M:%S.%f")
)

# =====================================================
# 9. FINAL VALIDATION
# =====================================================

print("\nValidating catalog...")

# Check duplicate NORAD IDs
duplicate_count = sat_catalog["norad_id"].duplicated().sum()

# Check ascending order
is_sorted = sat_catalog["norad_id"].is_monotonic_increasing

# Check for missing NORAD IDs
missing_ids = sat_catalog["norad_id"].isna().sum()

print(f"Duplicate NORAD IDs: {duplicate_count:,}")
print(f"Missing NORAD IDs: {missing_ids:,}")
print(f"Sorted ascending: {is_sorted}")

if duplicate_count != 0 or not is_sorted or missing_ids != 0:
    raise ValueError("Catalog validation failed!")

# =====================================================
# 10. EXPORT CLEAN CSV
# =====================================================

print("\nExporting CSV...")

sat_catalog.to_csv(
    output_file,
    index=False,
    encoding="utf-8",
    na_rep=""
)

# =====================================================
# 11. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 55)
print("SATELLITE CATALOG EXPORT COMPLETE")
print("=" * 55)

print(f"Total unique satellites: {len(sat_catalog):,}")

if not sat_catalog.empty:
    print(
        f"Smallest NORAD ID: "
        f"{sat_catalog['norad_id'].min():,}"
    )

    print(
        f"Largest NORAD ID: "
        f"{sat_catalog['norad_id'].max():,}"
    )

print(f"Output file: {output_file}")

print("\nFirst 10 satellites:")
print(
    sat_catalog.head(10).to_string(index=False)
)

print("\nLast 10 satellites:")
print(
    sat_catalog.tail(10).to_string(index=False)
)

print("\nCSV successfully saved!")
