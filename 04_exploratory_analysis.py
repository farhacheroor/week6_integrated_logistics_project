import pandas as pd
import matplotlib.pyplot as plt
import os

# --------------------------------------------------
# STEP 1: CONFIGURATION
# --------------------------------------------------

PROCESSED_FOLDER = "data/processed"
OUTPUT_FOLDER = "output"
CHART_FOLDER = "output/charts"

os.makedirs(CHART_FOLDER, exist_ok=True)

months = [
    "2025-01",
    "2025-02",
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06"
]

# --------------------------------------------------
# STEP 2: LOAD MONTHLY LOCATION DEMAND
# --------------------------------------------------

location_data = pd.read_csv(
    os.path.join(
        PROCESSED_FOLDER,
        "monthly_location_demand.csv"
    )
)

# Exclude non-geographic/special categories
# for borough comparisons
valid_boroughs = [
    "Manhattan",
    "Brooklyn",
    "Queens",
    "Bronx",
    "Staten Island"
]

borough_data = location_data[
    location_data["Borough"].isin(valid_boroughs)
].copy()

# --------------------------------------------------
# STEP 3: TOTAL PICKUPS BY LOCATION
# --------------------------------------------------

location_summary = (
    location_data
    .groupby(
        ["LocationID", "Borough", "Zone"],
        dropna=False
    )["Pickup_Count"]
    .sum()
    .reset_index()
    .sort_values(
        "Pickup_Count",
        ascending=False
    )
)

print("\nTOP 15 PICKUP LOCATIONS")
print("=" * 70)

print(
    location_summary.head(15).to_string(index=False)
)

location_summary.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "location_demand_summary.csv"
    ),
    index=False
)

# --------------------------------------------------
# STEP 4: BOROUGH-WISE DEMAND
# --------------------------------------------------

borough_summary = (
    borough_data
    .groupby("Borough")["Pickup_Count"]
    .sum()
    .sort_values(ascending=False)
)

print("\nBOROUGH-WISE PICKUPS")
print("=" * 70)
print(borough_summary)

borough_summary.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "borough_demand_summary.csv"
    )
)

# --------------------------------------------------
# STEP 5: MONTHLY DEMAND TREND
# --------------------------------------------------

monthly_summary = (
    location_data
    .groupby("Month")["Pickup_Count"]
    .sum()
    .reindex(months)
)

print("\nMONTHLY PICKUP DEMAND")
print("=" * 70)
print(monthly_summary)

monthly_summary.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "monthly_demand_summary.csv"
    )
)

# --------------------------------------------------
# STEP 6: CHART 1 - TOP 15 LOCATIONS
# --------------------------------------------------

top_locations = location_summary.head(15).copy()

plt.figure(figsize=(12, 7))

plt.barh(
    top_locations["Zone"] + " (" +
    top_locations["LocationID"].astype(str) + ")",
    top_locations["Pickup_Count"]
)

plt.gca().invert_yaxis()

plt.title("Top 15 Taxi Pickup Locations")
plt.xlabel("Total Number of Pickups")
plt.ylabel("Taxi Zone")

plt.tight_layout()

plt.savefig(
    os.path.join(
        CHART_FOLDER,
        "top_15_pickup_locations.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 7: CHART 2 - BOROUGH DEMAND
# --------------------------------------------------

plt.figure(figsize=(10, 6))

borough_summary.plot(
    kind="bar"
)

plt.title("Taxi Pickup Demand by Borough")
plt.xlabel("Borough")
plt.ylabel("Total Pickups")

plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    os.path.join(
        CHART_FOLDER,
        "borough_demand.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 8: CHART 3 - MONTHLY DEMAND
# --------------------------------------------------

plt.figure(figsize=(10, 6))

monthly_summary.plot(
    marker="o"
)

plt.title("Monthly Taxi Pickup Demand")
plt.xlabel("Month")
plt.ylabel("Total Pickups")

plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    os.path.join(
        CHART_FOLDER,
        "monthly_demand_trend.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 9: SELECT TOP 20 LOCATIONS
# --------------------------------------------------

top_20_ids = (
    location_summary
    .head(20)["LocationID"]
    .tolist()
)

print("\nSelected top 20 locations:")
print(top_20_ids)

# --------------------------------------------------
# STEP 10: BUILD HOURLY LOCATION DEMAND
# --------------------------------------------------

hourly_results = []

for month in months:

    print("\nProcessing hourly data:", month)

    filepath = os.path.join(
        PROCESSED_FOLDER,
        f"cleaned_taxi_{month}.parquet"
    )

    df = pd.read_parquet(
        filepath,
        columns=[
            "tpep_pickup_datetime",
            "PULocationID"
        ]
    )

    # Retain top 20 locations
    df = df[
        df["PULocationID"].isin(top_20_ids)
    ].copy()

    # Create hourly timestamp
    df["pickup_hour"] = (
        df["tpep_pickup_datetime"]
        .dt.floor("h")
    )

    # Count pickups by hour and location
    hourly = (
        df.groupby(
            ["pickup_hour", "PULocationID"]
        )
        .size()
        .reset_index(name="trip_count")
    )

    hourly_results.append(hourly)

    print("Hourly records:", len(hourly))


# Combine monthly results
hourly_location_data = pd.concat(
    hourly_results,
    ignore_index=True
)

hourly_location_data = (
    hourly_location_data
    .groupby(
        ["pickup_hour", "PULocationID"],
        as_index=False
    )["trip_count"]
    .sum()
)

# Save as Parquet
hourly_location_data.to_parquet(
    os.path.join(
        PROCESSED_FOLDER,
        "hourly_location_demand.parquet"
    ),
    index=False
)

print("\nHOURLY LOCATION DATASET")
print("=" * 70)

print("Shape:", hourly_location_data.shape)

print(
    hourly_location_data.head(10).to_string(index=False)
)

print(
    "\nNumber of locations:",
    hourly_location_data["PULocationID"].nunique()
)

print(
    "Total pickups represented:",
    hourly_location_data["trip_count"].sum()
)

print("\nAll EDA charts saved successfully!")
print("Hourly location dataset saved successfully!")
