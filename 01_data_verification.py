import pandas as pd
import os

# --------------------------------------------------
# STEP 1: DEFINE DATASET LOCATION
# --------------------------------------------------

DATA_FOLDER = "data/raw"

months = [
    "2025-01",
    "2025-02",
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06"
]

# --------------------------------------------------
# STEP 2: REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount"
]

# --------------------------------------------------
# STEP 3: VERIFY EACH MONTHLY DATASET
# --------------------------------------------------

verification_results = []

for month in months:

    filename = f"yellow_tripdata_{month}.parquet"
    filepath = os.path.join(DATA_FOLDER, filename)

    print("\n" + "=" * 60)
    print("VERIFYING:", filename)
    print("=" * 60)

    if not os.path.exists(filepath):
        print("ERROR: File not found!")
        continue

    try:
        df = pd.read_parquet(filepath)

        print("Dataset loaded successfully!")
        print("Shape:", df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        # Check required columns
        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            print("\nMissing required columns:", missing_columns)
        else:
            print("\nAll required columns are available.")

        # Check missing values in required columns
        available_columns = [
            col for col in required_columns
            if col in df.columns
        ]

        print("\nMissing values in required columns:")
        print(df[available_columns].isnull().sum())

        # Check duplicate records
        duplicate_count = df.duplicated().sum()
        print("\nDuplicate records:", duplicate_count)

        # Check pickup datetime range
        if "tpep_pickup_datetime" in df.columns:

            print("\nPickup datetime range:")
            print("Minimum:", df["tpep_pickup_datetime"].min())
            print("Maximum:", df["tpep_pickup_datetime"].max())

        # Check unique pickup and drop-off locations
        if "PULocationID" in df.columns:

            print(
                "\nUnique pickup locations:",
                df["PULocationID"].nunique()
            )

        if "DOLocationID" in df.columns:

            print(
                "Unique drop-off locations:",
                df["DOLocationID"].nunique()
            )

        verification_results.append({
            "Month": month,
            "Rows": df.shape[0],
            "Columns": df.shape[1],
            "Missing_Required_Columns": len(missing_columns),
            "Duplicate_Records": duplicate_count,
            "Unique_Pickup_Locations": (
                df["PULocationID"].nunique()
                if "PULocationID" in df.columns else None
            )
        })

    except Exception as e:

        print("ERROR while reading dataset:", e)


# --------------------------------------------------
# STEP 4: SAVE VERIFICATION SUMMARY
# --------------------------------------------------

if verification_results:

    summary_df = pd.DataFrame(verification_results)

    os.makedirs("output/reports", exist_ok=True)

    summary_df.to_csv(
        "output/reports/dataset_verification_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL DATASET VERIFICATION SUMMARY")
    print("=" * 60)

    print(summary_df.to_string(index=False))

    print("\nVerification summary saved successfully!")

else:

    print("\nNo datasets were successfully verified.")
