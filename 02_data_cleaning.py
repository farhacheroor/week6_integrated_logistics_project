import pandas as pd
import numpy as np
import os

# --------------------------------------------------
# STEP 1: CONFIGURATION
# --------------------------------------------------

RAW_FOLDER = "data/raw"
PROCESSED_FOLDER = "data/processed"

os.makedirs(PROCESSED_FOLDER, exist_ok=True)

months = [
    "2025-01",
    "2025-02",
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06"
]

required_columns = [
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount"
]

cleaning_summary = []

# --------------------------------------------------
# STEP 2: PROCESS EACH MONTH
# --------------------------------------------------

for month in months:

    filename = f"yellow_tripdata_{month}.parquet"
    filepath = os.path.join(RAW_FOLDER, filename)

    print("\n" + "=" * 65)
    print("CLEANING:", filename)
    print("=" * 65)

    df = pd.read_parquet(
        filepath,
        columns=required_columns
    )

    original_rows = len(df)

    # Convert pickup datetime
    df["tpep_pickup_datetime"] = pd.to_datetime(
        df["tpep_pickup_datetime"],
        errors="coerce"
    )

    # Convert location IDs to numeric
    df["PULocationID"] = pd.to_numeric(
        df["PULocationID"],
        errors="coerce"
    )

    df["DOLocationID"] = pd.to_numeric(
        df["DOLocationID"],
        errors="coerce"
    )

    # Count invalid pickup datetime values
    invalid_datetime = (
        df["tpep_pickup_datetime"].isna()
    ).sum()

    # Count missing pickup location IDs
    missing_pickup_location = (
        df["PULocationID"].isna()
    ).sum()

    # Count records outside the expected month
    valid_datetime_mask = (
        df["tpep_pickup_datetime"].notna()
    )

    expected_month_mask = (
        df["tpep_pickup_datetime"].dt.strftime("%Y-%m")
        == month
    )

    outside_month = (
        valid_datetime_mask & ~expected_month_mask
    ).sum()

    # Keep only records belonging to the expected month
    df = df[
        valid_datetime_mask & expected_month_mask
    ].copy()

    # Keep records with a valid numeric pickup location
    df = df[
        df["PULocationID"].notna()
    ].copy()

    # Location IDs should be whole numbers
    integer_location_mask = (
        df["PULocationID"]
        == np.floor(df["PULocationID"])
    )

    invalid_location_format = (
        ~integer_location_mask
    ).sum()

    df = df[integer_location_mask].copy()

    # Convert location IDs to integer type
    df["PULocationID"] = (
        df["PULocationID"].astype("int16")
    )

    # Convert drop-off IDs when available
    df["DOLocationID"] = (
        df["DOLocationID"].astype("Int16")
    )

    # Check exact duplicates in selected columns
    duplicates = df.duplicated().sum()

    # Preserve the first copy of exact duplicate records
    df = df.drop_duplicates().copy()

    cleaned_rows = len(df)

    # --------------------------------------------------
    # STEP 3: SAVE CLEANED MONTHLY DATASET
    # --------------------------------------------------

    output_filename = (
        f"cleaned_taxi_{month}.parquet"
    )

    output_path = os.path.join(
        PROCESSED_FOLDER,
        output_filename
    )

    df.to_parquet(
        output_path,
        index=False
    )

    # --------------------------------------------------
    # STEP 4: DISPLAY RESULTS
    # --------------------------------------------------

    print("Original rows:", original_rows)
    print("Invalid datetime:", invalid_datetime)
    print("Outside expected month:", outside_month)
    print("Missing pickup location:", missing_pickup_location)
    print("Invalid location format:", invalid_location_format)
    print("Duplicate records:", duplicates)
    print("Cleaned rows:", cleaned_rows)

    print(
        "Unique pickup locations:",
        df["PULocationID"].nunique()
    )

    print("Saved:", output_path)

    cleaning_summary.append({
        "Month": month,
        "Original_Rows": original_rows,
        "Invalid_Datetime": invalid_datetime,
        "Outside_Expected_Month": outside_month,
        "Missing_Pickup_Location": missing_pickup_location,
        "Invalid_Location_Format": invalid_location_format,
        "Duplicate_Records_Removed": duplicates,
        "Cleaned_Rows": cleaned_rows,
        "Unique_Pickup_Locations": df["PULocationID"].nunique()
    })


# --------------------------------------------------
# STEP 5: SAVE CLEANING SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(cleaning_summary)

summary_path = os.path.join(
    "output",
    "reports",
    "data_cleaning_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("FINAL DATA CLEANING SUMMARY")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nTotal original records:",
      summary_df["Original_Rows"].sum())

print("Total cleaned records:",
      summary_df["Cleaned_Rows"].sum())

print("\nCleaning completed successfully!")
print("Summary saved:", summary_path)
