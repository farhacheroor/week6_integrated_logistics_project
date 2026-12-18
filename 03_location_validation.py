import pandas as pd
import os

# --------------------------------------------------
# STEP 1: FILE PATHS
# --------------------------------------------------

DATA_FOLDER = "data/raw"
PROCESSED_FOLDER = "data/processed"
REPORT_FOLDER = "output/reports"

LOOKUP_FILE = os.path.join(
    DATA_FOLDER,
    "taxi_zone_lookup.csv"
)

os.makedirs(REPORT_FOLDER, exist_ok=True)

months = [
    "2025-01",
    "2025-02",
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06"
]

# --------------------------------------------------
# STEP 2: LOAD OFFICIAL TAXI ZONE LOOKUP
# --------------------------------------------------

zones = pd.read_csv(LOOKUP_FILE)

# Standardize column names
zones.columns = zones.columns.str.strip()

print("LOOKUP TABLE")
print("=" * 60)
print("Shape:", zones.shape)
print("Columns:", zones.columns.tolist())

required_lookup_columns = [
    "LocationID",
    "Borough",
    "Zone",
    "service_zone"
]

missing_columns = [
    col for col in required_lookup_columns
    if col not in zones.columns
]

if missing_columns:
    raise ValueError(
        f"Lookup table is missing columns: {missing_columns}"
    )

zones["LocationID"] = pd.to_numeric(
    zones["LocationID"],
    errors="coerce"
)

if zones["LocationID"].isna().any():
    raise ValueError("Lookup contains invalid LocationID values.")

if zones["LocationID"].duplicated().any():
    raise ValueError("Lookup contains duplicate LocationID values.")

zones["LocationID"] = zones["LocationID"].astype(int)

print("\nNumber of lookup records:", len(zones))
print("Unique location IDs:", zones["LocationID"].nunique())

print("\nBorough distribution:")
print(zones["Borough"].value_counts(dropna=False))

# --------------------------------------------------
# STEP 3: COLLECT PICKUP LOCATIONS FROM ALL MONTHS
# --------------------------------------------------

all_location_sets = []
monthly_location_summary = []
monthly_frequency = []

for month in months:

    filepath = os.path.join(
        PROCESSED_FOLDER,
        f"cleaned_taxi_{month}.parquet"
    )

    df = pd.read_parquet(
        filepath,
        columns=["PULocationID"]
    )

    location_counts = (
        df["PULocationID"]
        .value_counts()
        .rename_axis("LocationID")
        .reset_index(name="Pickup_Count")
    )

    location_counts["Month"] = month

    monthly_frequency.append(location_counts)

    unique_ids = set(
        df["PULocationID"].dropna().unique()
    )

    all_location_sets.append(unique_ids)

    monthly_location_summary.append({
        "Month": month,
        "Unique_Pickup_Locations": len(unique_ids),
        "Pickup_Records": len(df)
    })

# --------------------------------------------------
# STEP 4: IDENTIFY COMMON AND UNMATCHED LOCATIONS
# --------------------------------------------------

all_used_ids = set.union(*all_location_sets)

common_ids = set.intersection(*all_location_sets)

lookup_ids = set(zones["LocationID"])

unmatched_ids = all_used_ids - lookup_ids
unused_lookup_ids = lookup_ids - all_used_ids

print("\nLOCATION VALIDATION")
print("=" * 60)

print("Unique IDs used across six months:", len(all_used_ids))
print("Locations present in all six months:", len(common_ids))
print("IDs not found in lookup:", len(unmatched_ids))
print("Lookup IDs not used in dataset:", len(unused_lookup_ids))

print("\nUnmatched location IDs:")
print(sorted(unmatched_ids))

print("\nUnused lookup location IDs:")
print(sorted(unused_lookup_ids))

# --------------------------------------------------
# STEP 5: SAVE MONTHLY LOCATION SUMMARY
# --------------------------------------------------

monthly_summary_df = pd.DataFrame(
    monthly_location_summary
)

monthly_summary_df.to_csv(
    os.path.join(
        REPORT_FOLDER,
        "monthly_location_summary.csv"
    ),
    index=False
)

# --------------------------------------------------
# STEP 6: SAVE ALL MONTHLY PICKUP COUNTS
# --------------------------------------------------

frequency_df = pd.concat(
    monthly_frequency,
    ignore_index=True
)

frequency_df = frequency_df.merge(
    zones,
    on="LocationID",
    how="left",
    indicator=True
)

frequency_df["Lookup_Match"] = (
    frequency_df["_merge"] == "both"
)

# frequency_df.drop(
#     columns=["_merge"],
#     inplace=True
# )

frequency_df = frequency_df.drop(columns=["_merge"])

frequency_df.to_csv(
    os.path.join(
        PROCESSED_FOLDER,
        "monthly_location_demand.csv"
    ),
    index=False
)

# --------------------------------------------------
# STEP 7: SAVE LOCATION VALIDATION SUMMARY
# --------------------------------------------------

validation_summary = pd.DataFrame({
    "Metric": [
        "Unique IDs used across six months",
        "Locations present in all six months",
        "IDs not found in official lookup",
        "Lookup IDs not used in dataset"
    ],
    "Value": [
        len(all_used_ids),
        len(common_ids),
        len(unmatched_ids),
        len(unused_lookup_ids)
    ]
})

validation_summary.to_csv(
    os.path.join(
        REPORT_FOLDER,
        "location_validation_summary.csv"
    ),
    index=False
)

print("\nFiles saved successfully:")
print("1. output/reports/monthly_location_summary.csv")
print("2. output/reports/location_validation_summary.csv")
print("3. data/processed/monthly_location_demand.csv")

print("\nLocation validation completed!")
