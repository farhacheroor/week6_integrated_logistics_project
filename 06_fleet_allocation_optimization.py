import os
import pandas as pd
import matplotlib.pyplot as plt
import pulp


# --------------------------------------------------
# 1. FOLDER SETUP
# --------------------------------------------------

os.makedirs("output/charts", exist_ok=True)
os.makedirs("output/reports", exist_ok=True)

print("=" * 65)
print("TAXI FLEET ALLOCATION OPTIMIZATION")
print("=" * 65)


# --------------------------------------------------
# 2. LOAD FORECASTING RESULTS
# --------------------------------------------------

prediction_file = (
    "output/reports/location_forecasting_predictions.csv"
)

location_file = (
    "data/processed/monthly_location_demand.csv"
)

predictions = pd.read_csv(prediction_file)

location_info = pd.read_csv(location_file)

print("\nPrediction dataset shape:", predictions.shape)


# --------------------------------------------------
# 3. CALCULATE AVERAGE HOURLY PREDICTED DEMAND
# --------------------------------------------------

demand = (
    predictions.groupby("PULocationID")
    ["predicted_demand"]
    .mean()
    .reset_index()
)

demand = demand.rename(
    columns={
        "predicted_demand": "Average_Predicted_Demand"
    }
)

# Get one borough and zone name per location.
location_names = (
    location_info[
        ["LocationID", "Borough", "Zone"]
    ]
    .drop_duplicates(subset=["LocationID"])
)

demand = demand.merge(
    location_names,
    left_on="PULocationID",
    right_on="LocationID",
    how="left"
)

demand = demand.drop(columns=["LocationID"])

demand = demand.sort_values(
    "Average_Predicted_Demand",
    ascending=False
).reset_index(drop=True)

print("\nAVERAGE HOURLY PREDICTED DEMAND")
print(demand.to_string(index=False))

total_predicted_demand = demand[
    "Average_Predicted_Demand"
].sum()

print(
    "\nTotal average hourly demand:",
    round(total_predicted_demand, 2)
)


# --------------------------------------------------
# 4. DEFINE PLANNING ASSUMPTIONS
# --------------------------------------------------

TOTAL_FLEET = 1000

PICKUPS_PER_TAXI_PER_HOUR = 1.2

print("\nOPTIMIZATION PARAMETERS")
print("Available taxis:", TOTAL_FLEET)
print(
    "Pickups per taxi per hour:",
    PICKUPS_PER_TAXI_PER_HOUR
)


# --------------------------------------------------
# 5. CREATE OPTIMIZATION MODEL
# --------------------------------------------------

model = pulp.LpProblem(
    "Taxi_Fleet_Allocation",
    pulp.LpMaximize
)

locations = demand["PULocationID"].tolist()

# Integer decision variable:
# Number of taxis allocated to each location.

model = pulp.LpProblem(
    "Taxi_Fleet_Allocation",
    pulp.LpMaximize
)
locations = [int(loc) for loc in demand["PULocationID"].tolist()]

taxis = model.add_variable_dicts(
        "Taxis",
        locations,
        lowBound=0,
        cat = "Integer"
    )

# Continuous variable:
# Number of pickups that can be served.

served = model.add_variable_dicts(
            "Served",
            locations,
            lowBound=0,
            cat = "Continous"
        )

# Minimum service coverage ratio across locations.
coverage = model.add_variable(
    "Minimum_Coverage",
    lowBound=0,
    upBound=1,
    cat="Continuous"
)


# --------------------------------------------------
# 6. ADD OPTIMIZATION CONSTRAINTS
# --------------------------------------------------

# Total taxis cannot exceed available fleet.

model += (
    pulp.lpSum(taxis[loc] for loc in locations)
    <= TOTAL_FLEET,
    "Fleet_Limit"
)

for _, row in demand.iterrows():

    loc = int(row["PULocationID"])

    predicted = float(
        row["Average_Predicted_Demand"]
    )

    # Served pickups cannot exceed predicted demand.
    model += (
        served[loc] <= predicted,
        f"Demand_Limit_{loc}"
    )

    # Service capacity depends on allocated taxis.
    model += (
        served[loc]
        <= PICKUPS_PER_TAXI_PER_HOUR * taxis[loc],
        f"Taxi_Capacity_{loc}"
    )

    # Each location must achieve at least
    # the common minimum coverage ratio.
    model += (
        served[loc] >= coverage * predicted,
        f"Fair_Coverage_{loc}"
    )


# --------------------------------------------------
# 7. DEFINE OBJECTIVE
# --------------------------------------------------

# Maximize the minimum demand coverage
# across all selected locations.

model.setObjective(coverage)


# --------------------------------------------------
# 8. SOLVE THE MODEL
# --------------------------------------------------

solve_stats = model.solve()

print("\n MODEL DIAGNOSTICS")
print("Objective:" , model.objective)
print("Problem sense:" , model.sense)
print("\n Variable count:" , len(model.variables()))
print("\n Taxi variable categories:")
for loc in locations[:3]:
    print(loc, taxis[loc].name, taxis[loc].cat)
print("\n Coverage variables:" , coverage.name , coverage.cat)
print("\n First five constraints:" )
for constraint in model.constraints()[:5]:
    print(constraint)

status = solve_stats.status_str

print("\nOPTIMIZATION STATUS:", status)

if status != "Optimal":
    raise RuntimeError(
        "Optimization did not find an optimal solution."
    )


# --------------------------------------------------
# 9. EXTRACT OPTIMIZATION RESULTS
# --------------------------------------------------

allocation = []

for _, row in demand.iterrows():

    loc = int(row["PULocationID"])

    predicted = float(
        row["Average_Predicted_Demand"]
    )

    assigned_taxis = int(
        round(pulp.value(taxis[loc]))
    )

    served_pickups = float(
        pulp.value(served[loc])
    )

    service_coverage = (
        served_pickups / predicted * 100
        if predicted > 0 else 0
    )

    allocation.append({
        "PULocationID": loc,
        "Borough": row["Borough"],
        "Zone": row["Zone"],
        "Predicted_Demand": predicted,
        "Allocated_Taxis": assigned_taxis,
        "Service_Capacity": (
            assigned_taxis
            * PICKUPS_PER_TAXI_PER_HOUR
        ),
        "Served_Pickups": served_pickups,
        "Unserved_Demand": max(
            0, predicted - served_pickups
        ),
        "Service_Coverage_Percent": service_coverage
    })


allocation_df = pd.DataFrame(allocation)

allocation_df = allocation_df.sort_values(
    "Allocated_Taxis",
    ascending=False
).reset_index(drop=True)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("OPTIMAL FLEET ALLOCATION")
print("=" * 65)

print(
    allocation_df.round(2).to_string(index=False)
)

print("\nTOTAL FLEET ALLOCATED:")
print(allocation_df["Allocated_Taxis"].sum())

print("\nTOTAL PREDICTED DEMAND:")
print(
    round(
        allocation_df["Predicted_Demand"].sum(),
        2
    )
)

print("\nTOTAL SERVED PICKUPS:")
print(
    round(
        allocation_df["Served_Pickups"].sum(),
        2
    )
)

print("\nTOTAL UNSERVED DEMAND:")
print(
    round(
        allocation_df["Unserved_Demand"].sum(),
        2
    )
)

print("\nMINIMUM SERVICE COVERAGE:")
print(
    round(pulp.value(coverage) * 100, 2),
    "%"
)


# --------------------------------------------------
# 11. SAVE ALLOCATION RESULTS
# --------------------------------------------------

allocation_df.to_csv(
    "output/reports/optimal_fleet_allocation.csv",
    index=False
)


# --------------------------------------------------
# 12. VISUALIZATION 1:
# PREDICTED DEMAND VS ALLOCATED TAXIS
# --------------------------------------------------

plot_data = allocation_df.sort_values(
    "Predicted_Demand",
    ascending=True
)

fig, ax1 = plt.subplots(figsize=(12, 8))

ax1.barh(
    plot_data["Zone"],
    plot_data["Predicted_Demand"],
    label="Predicted Demand"
)

ax1.set_xlabel("Average Predicted Pickups per Hour")
ax1.set_ylabel("Pickup Zone")
ax1.set_title(
    "Predicted Demand and Fleet Allocation by Location"
)

ax2 = ax1.twiny()

ax2.plot(
    plot_data["Allocated_Taxis"],
    plot_data["Zone"],
    marker="o",
    linestyle="",
    label="Allocated Taxis"
)

ax2.set_xlabel("Number of Allocated Taxis")

fig.tight_layout()

plt.savefig(
    "output/charts/fleet_allocation_by_location.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. VISUALIZATION 2:
# SERVICE COVERAGE BY LOCATION
# --------------------------------------------------

coverage_plot = allocation_df.sort_values(
    "Service_Coverage_Percent",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    coverage_plot["Zone"],
    coverage_plot["Service_Coverage_Percent"]
)

plt.xlabel("Service Coverage (%)")
plt.ylabel("Pickup Zone")
plt.title("Optimized Demand Coverage by Pickup Location")

plt.tight_layout()

plt.savefig(
    "output/charts/fleet_service_coverage.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. SAVE OPTIMIZATION SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Optimization Status",
        "Available Fleet",
        "Allocated Fleet",
        "Total Predicted Demand",
        "Total Served Pickups",
        "Total Unserved Demand",
        "Minimum Service Coverage",
        "Pickups Per Taxi Per Hour"
    ],
    "Value": [
        status,
        TOTAL_FLEET,
        allocation_df["Allocated_Taxis"].sum(),
        allocation_df["Predicted_Demand"].sum(),
        allocation_df["Served_Pickups"].sum(),
        allocation_df["Unserved_Demand"].sum(),
        pulp.value(coverage) * 100,
        PICKUPS_PER_TAXI_PER_HOUR
    ]
})

summary.to_csv(
    "output/reports/fleet_optimization_summary.csv",
    index=False
)


# --------------------------------------------------
# 15. COMPLETION MESSAGE
# --------------------------------------------------

print("\n" + "=" * 65)
print("FLEET OPTIMIZATION COMPLETED")
print("=" * 65)

print("Allocation report saved.")
print("Optimization summary saved.")
print("Both charts saved successfully.")
