import os
import pandas as pd
import matplotlib.pyplot as plt
import pulp


# --------------------------------------------------
# 1. SETUP
# --------------------------------------------------

os.makedirs("output/charts", exist_ok=True)
os.makedirs("output/reports", exist_ok=True)

print("=" * 65)
print("FLEET CAPACITY SCENARIO ANALYSIS")
print("=" * 65)


# --------------------------------------------------
# 2. LOAD FORECASTED DEMAND
# --------------------------------------------------

predictions = pd.read_csv(
    "output/reports/location_forecasting_predictions.csv"
)

demand = (
    predictions.groupby("PULocationID")["predicted_demand"]
    .mean()
    .to_dict()
)

locations = sorted(demand.keys())

print("Number of locations:", len(locations))
print("Total average hourly demand:", round(sum(demand.values()), 2))


# --------------------------------------------------
# 3. DEFINE SCENARIOS
# --------------------------------------------------

fleet_scenarios = [500, 750, 1000, 1250, 1500]

PICKUPS_PER_TAXI_PER_HOUR = 1.2

scenario_results = []


# --------------------------------------------------
# 4. SOLVE EACH SCENARIO
# --------------------------------------------------

for fleet_size in fleet_scenarios:

    print("\nTesting fleet size:", fleet_size)

    model = pulp.LpProblem(
        f"Fleet_Scenario_{fleet_size}",
        pulp.LpMaximize
    )

    taxis = model.add_variable_dicts(
        "Taxis",
        locations,
        lowBound=0,
        cat="Integer"
    )

    served = model.add_variable_dicts(
        "Served",
        locations,
        lowBound=0,
        cat="Continuous"
    )

    coverage = model.add_variable(
        "Minimum_Coverage",
        lowBound=0,
        upBound=1,
        cat="Continuous"
    )

    # Fleet limit
    model += (
        pulp.lpSum(taxis[loc] for loc in locations)
        <= fleet_size
    )

    for loc in locations:

        predicted = float(demand[loc])

        # Cannot serve more than forecast demand.
        model += served[loc] <= predicted

        # Taxi service capacity.
        model += (
            served[loc]
            <= PICKUPS_PER_TAXI_PER_HOUR * taxis[loc]
        )

        # Minimum coverage requirement.
        model += served[loc] >= coverage * predicted

    # Maximize minimum coverage.
    model.setObjective(coverage)

    solve_stats = model.solve()
    status = solve_stats.status_str

    print("Status:", status)

    if status != "Optimal":
        raise RuntimeError(
            f"Optimization failed for fleet size {fleet_size}"
        )

    allocated = sum(
        pulp.value(taxis[loc])
        for loc in locations
    )

    total_served = sum(
        pulp.value(served[loc])
        for loc in locations
    )

    total_demand = sum(demand.values())

    total_unserved = total_demand - total_served

    minimum_coverage = pulp.value(coverage) * 100

    overall_coverage = (
        total_served / total_demand * 100
    )

    scenario_results.append({
        "Fleet_Size": fleet_size,
        "Allocated_Taxis": allocated,
        "Total_Demand_Per_Hour": total_demand,
        "Served_Pickups_Per_Hour": total_served,
        "Unserved_Pickups_Per_Hour": total_unserved,
        "Minimum_Coverage_Percent": minimum_coverage,
        "Overall_Coverage_Percent": overall_coverage,
        "Solver_Status": status
    })


# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

results = pd.DataFrame(scenario_results)

print("\n" + "=" * 65)
print("FLEET SCENARIO COMPARISON")
print("=" * 65)

print(results.round(2).to_string(index=False))


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    "output/reports/fleet_scenario_comparison.csv",
    index=False
)


# --------------------------------------------------
# 7. VISUALIZATION 1:
# FLEET SIZE VS SERVICE COVERAGE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results["Fleet_Size"],
    results["Minimum_Coverage_Percent"],
    marker="o",
    label="Minimum Location Coverage"
)

plt.plot(
    results["Fleet_Size"],
    results["Overall_Coverage_Percent"],
    marker="s",
    label="Overall Weighted Coverage"
)

plt.xlabel("Available Fleet Size")
plt.ylabel("Service Coverage (%)")
plt.title("Impact of Fleet Size on Demand Coverage")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "output/charts/fleet_size_vs_coverage.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. VISUALIZATION 2:
# FLEET SIZE VS UNSERVED DEMAND
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results["Fleet_Size"],
    results["Unserved_Pickups_Per_Hour"],
    marker="o"
)

plt.xlabel("Available Fleet Size")
plt.ylabel("Unserved Pickups per Hour")
plt.title("Impact of Fleet Size on Unserved Demand")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "output/charts/fleet_size_vs_unserved_demand.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 65)
print("SCENARIO ANALYSIS COMPLETED")
print("=" * 65)

print("Scenario report saved.")
print("Both scenario charts saved successfully.")
