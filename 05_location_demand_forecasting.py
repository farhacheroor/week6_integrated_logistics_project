import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. FOLDER SETUP
# --------------------------------------------------

os.makedirs("output/charts", exist_ok=True)
os.makedirs("output/reports", exist_ok=True)

INPUT_FILE = "data/processed/hourly_location_demand.parquet"

print("=" * 65)
print("LOCATION-WISE HOURLY DEMAND FORECASTING")
print("=" * 65)


# --------------------------------------------------
# 2. LOAD HOURLY LOCATION DATA
# --------------------------------------------------

df = pd.read_parquet(INPUT_FILE)

df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

print("\nOriginal hourly dataset")
print("Shape:", df.shape)
print("Number of locations:", df["PULocationID"].nunique())
print("Total pickups:", df["trip_count"].sum())


# --------------------------------------------------
# 3. CONVERT NEW YORK LOCAL TIME TO UTC
# --------------------------------------------------

# NYC taxi pickup timestamps are treated as local
# New York timestamps.

if df["pickup_hour"].dt.tz is None:
    df["pickup_hour_utc"] = (
        df["pickup_hour"]
        .dt.tz_localize(
            "America/New_York",
            nonexistent="NaT",
            ambiguous="NaT"
        )
        .dt.tz_convert("UTC")
    )
else:
    df["pickup_hour_utc"] = (
        df["pickup_hour"].dt.tz_convert("UTC")
    )

# Remove timestamps that cannot represent a valid
# local New York time.
invalid_time_count = df["pickup_hour_utc"].isna().sum()

df = df.dropna(subset=["pickup_hour_utc"])

print("\nInvalid/nonexistent local timestamps excluded:", invalid_time_count)


# --------------------------------------------------
# 4. AGGREGATE HOURLY DEMAND
# --------------------------------------------------

hourly = (
    df.groupby(
        ["pickup_hour_utc", "PULocationID"],
        as_index=False
    )["trip_count"]
    .sum()
)

locations = sorted(hourly["PULocationID"].unique())

all_hours = pd.date_range(
    start=hourly["pickup_hour_utc"].min().floor("h"),
    end=hourly["pickup_hour_utc"].max().floor("h"),
    freq="h"
)

print("\nNumber of actual hourly timestamps:", len(all_hours))
print("Selected locations:", len(locations))


# --------------------------------------------------
# 5. CREATE COMPLETE HOURLY PANEL
# --------------------------------------------------

full_index = pd.MultiIndex.from_product(
    [all_hours, locations],
    names=["pickup_hour_utc", "PULocationID"]
)

hourly_panel = (
    hourly.set_index(
        ["pickup_hour_utc", "PULocationID"]
    )["trip_count"]
    .reindex(full_index, fill_value=0)
    .reset_index()
)

hourly_panel["trip_count"] = (
    hourly_panel["trip_count"].astype(int)
)

hourly_panel = hourly_panel.sort_values(
    ["PULocationID", "pickup_hour_utc"]
).reset_index(drop=True)

print("\nComplete hourly panel")
print("Shape:", hourly_panel.shape)
print("Expected rows:", len(all_hours) * len(locations))
print("Actual rows:", len(hourly_panel))
print("Total pickups in panel:", hourly_panel["trip_count"].sum())


# --------------------------------------------------
# 6. CREATE TIME-BASED FEATURES
# --------------------------------------------------

# Convert UTC timestamps back to New York time
# to extract local calendar features.

local_time = (
    hourly_panel["pickup_hour_utc"]
    .dt.tz_convert("America/New_York")
)

hourly_panel["hour"] = local_time.dt.hour
hourly_panel["day_of_week"] = local_time.dt.dayofweek
hourly_panel["day"] = local_time.dt.day
hourly_panel["month"] = local_time.dt.month
hourly_panel["is_weekend"] = (
    hourly_panel["day_of_week"] >= 5
).astype(int)


# --------------------------------------------------
# 7. CREATE HISTORICAL DEMAND FEATURES
# --------------------------------------------------

grouped_demand = hourly_panel.groupby(
    "PULocationID"
)["trip_count"]

hourly_panel["lag_1"] = grouped_demand.shift(1)
hourly_panel["lag_24"] = grouped_demand.shift(24)
hourly_panel["lag_168"] = grouped_demand.shift(168)

hourly_panel["rolling_mean_24"] = (
    hourly_panel.groupby("PULocationID")["trip_count"]
    .transform(
        lambda x: x.shift(1).rolling(window=24).mean()
    )
)

print("\nFeatures created successfully.")


# --------------------------------------------------
# 8. REMOVE ROWS WITHOUT HISTORICAL FEATURES
# --------------------------------------------------

feature_columns = [
    "PULocationID",
    "hour",
    "day_of_week",
    "day",
    "month",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
]

model_data = hourly_panel.dropna(
    subset=feature_columns + ["trip_count"]
).copy()

print("\nModel dataset")
print("Shape:", model_data.shape)
print("Locations:", model_data["PULocationID"].nunique())


# --------------------------------------------------
# 9. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

unique_times = np.sort(
    model_data["pickup_hour_utc"].unique()
)

split_position = int(len(unique_times) * 0.80)
split_time = unique_times[split_position]

train_data = model_data[
    model_data["pickup_hour_utc"] < split_time
].copy()

test_data = model_data[
    model_data["pickup_hour_utc"] >= split_time
].copy()

X_train = train_data[feature_columns]
y_train = train_data["trip_count"]

X_test = test_data[feature_columns]
y_test = test_data["trip_count"]

print("\nTRAIN-TEST SPLIT")
print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))
print("Training ends:", train_data["pickup_hour_utc"].max())
print("Testing starts:", test_data["pickup_hour_utc"].min())


# --------------------------------------------------
# 10. SEASONAL BASELINE
# --------------------------------------------------

baseline_predictions = test_data["lag_168"].values

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test, baseline_predictions
)

print("\nWEEKLY SEASONAL BASELINE")
print("MAE:", round(baseline_mae, 3))
print("RMSE:", round(baseline_rmse, 3))
print("R2:", round(baseline_r2, 4))


# --------------------------------------------------
# 11. TRAIN RANDOM FOREST MODEL
# --------------------------------------------------

print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=18,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Random Forest training completed.")


# --------------------------------------------------
# 12. GENERATE TEST PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)

# Demand cannot be negative.
predictions = np.maximum(predictions, 0)

rf_mae = mean_absolute_error(y_test, predictions)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

rf_r2 = r2_score(y_test, predictions)

print("\nRANDOM FOREST RESULTS")
print("MAE:", round(rf_mae, 3))
print("RMSE:", round(rf_rmse, 3))
print("R2:", round(rf_r2, 4))


# --------------------------------------------------
# 13. COMPARE BASELINE AND RANDOM FOREST
# --------------------------------------------------

comparison = pd.DataFrame({
    "Model": [
        "Weekly Seasonal Baseline",
        "Random Forest"
    ],
    "MAE": [
        baseline_mae,
        rf_mae
    ],
    "RMSE": [
        baseline_rmse,
        rf_rmse
    ],
    "R2": [
        baseline_r2,
        rf_r2
    ]
})

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "output/reports/location_forecasting_model_comparison.csv",
    index=False
)


# --------------------------------------------------
# 14. SAVE ACTUAL AND PREDICTED DEMAND
# --------------------------------------------------

results = test_data[
    ["pickup_hour_utc", "PULocationID", "trip_count"]
].copy()

results = results.rename(
    columns={"trip_count": "actual_demand"}
)

results["predicted_demand"] = predictions
results["baseline_prediction"] = baseline_predictions

results.to_csv(
    "output/reports/location_forecasting_predictions.csv",
    index=False
)


# --------------------------------------------------
# 15. LOCATION-WISE MODEL PERFORMANCE
# --------------------------------------------------

location_results = []

for location_id, group in results.groupby("PULocationID"):

    location_mae = mean_absolute_error(
        group["actual_demand"],
        group["predicted_demand"]
    )

    location_rmse = np.sqrt(
        mean_squared_error(
            group["actual_demand"],
            group["predicted_demand"]
        )
    )

    location_results.append({
        "PULocationID": location_id,
        "Test_Hours": len(group),
        "Actual_Pickups": group["actual_demand"].sum(),
        "Predicted_Pickups": group["predicted_demand"].sum(),
        "MAE": location_mae,
        "RMSE": location_rmse
    })

location_performance = pd.DataFrame(location_results)

location_performance = location_performance.sort_values(
    "MAE", ascending=False
)

print("\nLOCATION-WISE PERFORMANCE")
print(location_performance.to_string(index=False))

location_performance.to_csv(
    "output/reports/location_wise_model_performance.csv",
    index=False
)


# --------------------------------------------------
# 16. FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    "output/reports/location_model_feature_importance.csv",
    index=False
)


# --------------------------------------------------
# 17. VISUALIZATION 1: FEATURE IMPORTANCE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "output/charts/location_feature_importance.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 18. VISUALIZATION 2: ACTUAL VS PREDICTED DEMAND
# --------------------------------------------------

hourly_comparison = (
    results.groupby("pickup_hour_utc")[
        ["actual_demand", "predicted_demand"]
    ]
    .sum()
)

plt.figure(figsize=(14, 6))

plt.plot(
    hourly_comparison.index,
    hourly_comparison["actual_demand"],
    label="Actual Demand"
)

plt.plot(
    hourly_comparison.index,
    hourly_comparison["predicted_demand"],
    label="Predicted Demand"
)

plt.title("Actual vs Predicted Hourly Demand - Top 20 Locations")
plt.xlabel("Time (UTC)")
plt.ylabel("Number of Pickups")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "output/charts/location_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 19. VISUALIZATION 3: LOCATION-WISE MAE
# --------------------------------------------------

plot_data = location_performance.sort_values(
    "MAE", ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    plot_data["PULocationID"].astype(str),
    plot_data["MAE"]
)

plt.title("Random Forest MAE by Pickup Location")
plt.xlabel("Mean Absolute Error")
plt.ylabel("Pickup Location ID")
plt.tight_layout()

plt.savefig(
    "output/charts/location_wise_mae.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 20. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("FORECASTING PROCESS COMPLETED")
print("=" * 65)

print("Baseline MAE:", round(baseline_mae, 3))
print("Random Forest MAE:", round(rf_mae, 3))

if baseline_mae > 0:
    improvement = (
        (baseline_mae - rf_mae) / baseline_mae
    ) * 100

    print(
        "MAE improvement over baseline:",
        round(improvement, 2),
        "%"
    )

print("\nReports saved in output/reports/")
print("Charts saved in output/charts/")
print("Location forecasting completed successfully.")

