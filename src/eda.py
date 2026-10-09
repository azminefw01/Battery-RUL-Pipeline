import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def run_eda(battery_data):

    # --------------------------------------------------
    # 1. Battery-level analytical dataset
    # --------------------------------------------------

    battery_summary = (
        battery_data
        .groupby("battery_id")
        .agg(
            chemistry=("chemistry", "first"),
            manufacturer=("manufacturer", "first"),
            climate_zone=("climate_zone", "first"),
            usage_strategy=("usage_strategy", "first"),
            dataset_split=("dataset_split", "first"),

            max_cycle=("max_cycle", "first"),
            initial_soh=("initial_soh", "first"),

            mean_dod=("depth_of_discharge_pct", "mean"),
            mean_high_soc=("high_soc_exposure_fraction", "mean"),
            mean_low_soc=("low_soc_exposure_fraction", "mean"),
            mean_charge_c_rate=("charge_c_rate", "mean"),
            mean_discharge_c_rate=("discharge_c_rate", "mean"),

            mean_ambient_temp=("ambient_temp_c", "mean"),
            mean_pack_temp=("pack_temp_c", "mean"),
            mean_pack_temp_rise=("pack_temp_rise_c", "mean"),
            mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),

            mean_soh_change_per_cycle=("soh_change_per_cycle", "mean"),
            mean_soh_change_per_hour=("soh_change_per_hour", "mean"),
            total_soh_degradation=("soh_degradation", "max")
        )
        .reset_index()
    )


    # --------------------------------------------------
    # 2. Battery-level climate operating profiles
    # --------------------------------------------------

    climate_profile = (
        battery_data
        .groupby(["battery_id", "climate_zone"])
        .agg(
            mean_dod=("depth_of_discharge_pct", "mean"),
            mean_charge_c_rate=("charge_c_rate", "mean"),
            mean_discharge_c_rate=("discharge_c_rate", "mean"),
            mean_high_soc=("high_soc_exposure_fraction", "mean"),
            mean_low_soc=("low_soc_exposure_fraction", "mean"),
            mean_ambient_temp=("ambient_temp_c", "mean"),
            mean_pack_temp=("pack_temp_c", "mean"),
            mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),
            mean_degradation=("soh_change_per_cycle", "mean"),
            mean_lifetime=("max_cycle", "first")
        )
        .reset_index()
    )


    # --------------------------------------------------
    # 3. Battery-level chemistry and climate summaries
    # --------------------------------------------------

    chemistry_climate = (
        battery_data
        .groupby(["battery_id", "chemistry", "climate_zone"])
        .agg(
            max_cycle=("max_cycle", "first"),
            mean_dod=("depth_of_discharge_pct", "mean"),
            mean_soh_change_per_cycle=("soh_change_per_cycle", "mean")
        )
        .reset_index()
    )


    # --------------------------------------------------
    # 4. Climate summary
    # --------------------------------------------------

    climate_summary = (
        climate_profile
        .groupby("climate_zone")
        .agg(
            batteries=("battery_id", "count"),
            mean_dod=("mean_dod", "mean"),
            mean_charge_c_rate=("mean_charge_c_rate", "mean"),
            mean_discharge_c_rate=("mean_discharge_c_rate", "mean"),
            mean_high_soc=("mean_high_soc", "mean"),
            mean_low_soc=("mean_low_soc", "mean"),
            mean_ambient_temp=("mean_ambient_temp", "mean"),
            mean_pack_temp=("mean_pack_temp", "mean"),
            mean_high_temp_hours=("mean_high_temp_hours", "mean"),
            mean_degradation=("mean_degradation", "mean"),
            mean_lifetime=("mean_lifetime", "mean")
        )
        .round(3)
    )


    # --------------------------------------------------
    # 5. Chemistry and climate summary
    # --------------------------------------------------

    chemistry_climate_summary = (
        chemistry_climate
        .groupby(["climate_zone", "chemistry"])
        .agg(
            batteries=("battery_id", "count"),
            mean_dod=("mean_dod", "mean"),
            mean_degradation=("mean_soh_change_per_cycle", "mean"),
            mean_lifetime=("max_cycle", "mean")
        )
        .round(3)
    )


    # --------------------------------------------------
    # 6. Group summaries
    # --------------------------------------------------

    group_summaries = {}

    for group_col in [
        "climate_zone",
        "usage_strategy",
        "chemistry",
        "manufacturer"
    ]:
        summary = (
            battery_summary
            .groupby(group_col)
            .agg(
                batteries=("battery_id", "count"),
                mean_lifetime=("max_cycle", "mean"),
                median_lifetime=("max_cycle", "median"),
                mean_degradation=("mean_soh_change_per_cycle", "mean")
            )
            .sort_values("mean_lifetime", ascending=False)
            .round(3)
        )

        group_summaries[group_col] = summary


    # --------------------------------------------------
    # 7. Eta-squared effect sizes
    # --------------------------------------------------

    def eta_squared(data, group_col, value_col):
        df = data[[group_col, value_col]].dropna()

        grand_mean = df[value_col].mean()

        group_stats = (
            df.groupby(group_col)[value_col]
            .agg(["count", "mean"])
        )

        between_ss = (
                group_stats["count"]
                * (group_stats["mean"] - grand_mean) ** 2
        ).sum()

        total_ss = (
                (df[value_col] - grand_mean) ** 2
        ).sum()

        if total_ss == 0:
            return float("nan")

        return between_ss / total_ss

    factors = [
        "climate_zone",
        "usage_strategy",
        "chemistry",
        "manufacturer"
    ]

    results = []

    for factor in factors:
        results.append({
            "factor": factor,
            "eta2_max_cycle": eta_squared(
                battery_summary,
                factor,
                "max_cycle"
            ),
            "eta2_degradation": eta_squared(
                battery_summary,
                factor,
                "mean_soh_change_per_cycle"
            )
        })

    eta_results = (
        pd.DataFrame(results)
        .sort_values("eta2_max_cycle", ascending=False)
        .round(4)
    )


    # --------------------------------------------------
    # 8. Visualization: Climate vs. lifecycle
    # --------------------------------------------------

    climate_order = [
        "Equatorial",
        "Temperate",
        "Desert",
        "Nordic"
    ]

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=battery_summary,
        x="climate_zone",
        y="max_cycle",
        order=climate_order
    )

    plt.title("Observed Maximum Cycle Count by Climate Zone")
    plt.xlabel("Climate Zone")
    plt.ylabel("Observed Maximum Cycle Count")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 9. Visualization: Climate vs. degradation
    # --------------------------------------------------

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=battery_summary,
        x="climate_zone",
        y="mean_soh_change_per_cycle",
        order=climate_order
    )

    plt.title("Mean SOH Degradation Rate by Climate Zone")
    plt.xlabel("Climate Zone")
    plt.ylabel("Mean SOH Change per Cycle")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 10. Visualization: Usage strategy vs. lifecycle
    # --------------------------------------------------

    strategy_order = [
        "Conservative",
        "Balanced",
        "Fast-Charge Heavy",
        "Aggressive"
    ]

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=battery_summary,
        x="usage_strategy",
        y="max_cycle",
        order=strategy_order
    )

    plt.title("Observed Maximum Cycle Count by Usage Strategy")
    plt.xlabel("Usage Strategy")
    plt.ylabel("Observed Maximum Cycle Count")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 11. Visualization: Usage strategy vs. degradation
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=battery_summary,
        x="usage_strategy",
        y="mean_soh_change_per_cycle",
        order=strategy_order
    )

    plt.title("Mean SOH Degradation Rate by Usage Strategy")
    plt.xlabel("Usage Strategy")
    plt.ylabel("Mean SOH Change per Cycle")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 12. Visualization: DoD vs. degradation by climate
    # --------------------------------------------------

    climate_order = [
        "Equatorial",
        "Temperate",
        "Desert",
        "Nordic"
    ]

    plt.figure(figsize=(10, 6))

    for climate in climate_order:
        climate_subset = battery_summary[
            battery_summary["climate_zone"] == climate
            ]

        x = climate_subset["mean_dod"]
        y = climate_subset["mean_soh_change_per_cycle"]

        plt.scatter(
            x,
            y,
            label=climate
        )

        slope, intercept = np.polyfit(x, y, 1)

        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = slope * x_line + intercept

        plt.plot(x_line, y_line)

    plt.title(
        "Depth of Discharge vs. SOH Degradation Rate by Climate"
    )
    plt.xlabel("Mean Depth of Discharge (%)")
    plt.ylabel("Mean SOH Change per Cycle")
    plt.legend(title="Climate Zone")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 13. Visualization: Chemistry vs. climate
    # --------------------------------------------------

    climate_order = [
        "Equatorial",
        "Temperate",
        "Desert",
        "Nordic"
    ]

    chemistry_order = ["LFP", "NCA", "NMC"]

    bar_width = 0.25
    x = np.arange(len(climate_order))

    plt.figure(figsize=(10, 6))

    for i, chemistry in enumerate(chemistry_order):
        degradation_values = [
            chemistry_climate_summary.loc[
                (climate, chemistry),
                "mean_degradation"
            ]
            for climate in climate_order
        ]

        plt.bar(
            x + (i - 1) * bar_width,
            degradation_values,
            bar_width,
            label=chemistry
        )

    plt.title("Mean SOH Degradation Rate by Chemistry and Climate")
    plt.xlabel("Climate Zone")
    plt.ylabel("Mean SOH Change per Cycle")
    plt.xticks(x, climate_order)
    plt.legend(title="Battery Chemistry")
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 14. Visualization: Standardized climate profiles
    # --------------------------------------------------

    profile_variables = [
        "mean_dod",
        "mean_charge_c_rate",
        "mean_discharge_c_rate",
        "mean_high_soc",
        "mean_ambient_temp",
        "mean_high_temp_hours"
    ]

    profile_labels = [
        "DoD",
        "Charge C-rate",
        "Discharge C-rate",
        "High-SOC Exposure",
        "Ambient Temperature",
        "High-Temp Hours"
    ]

    profile_data = (
        climate_profile
        .groupby("climate_zone")[profile_variables]
        .mean()
    )

    profile_z = (
                        profile_data - profile_data.mean()
                ) / profile_data.std()

    climate_order = [
        "Equatorial",
        "Temperate",
        "Desert",
        "Nordic"
    ]

    plt.figure(figsize=(12, 6))

    for climate in climate_order:
        values = profile_z.loc[climate, profile_variables]

        plt.plot(
            profile_labels,
            values,
            marker="o",
            label=climate
        )

    plt.axhline(0, linewidth=1)
    plt.title("Standardized Operating Profiles by Climate Zone")
    plt.xlabel("Operating Characteristic")
    plt.ylabel("Standardized Value (Z-score)")
    plt.xticks(rotation=20)
    plt.legend(title="Climate Zone")
    plt.tight_layout()
    plt.show()


    # print("EDA analytical datasets created.")
    # print("Battery summary:", battery_summary.shape)
    # print("Climate profile:", climate_profile.shape)
    # print("Chemistry-climate data:", chemistry_climate.shape)
    #
    # print("\\nClimate summary:")
    # print(climate_summary)
    #
    # print("\\nChemistry-climate summary:")
    # print(chemistry_climate_summary)
    #
    # print("\\nGroup summaries:")
    # print(group_summaries)
    #
    # print("\\nEffect-size results:")
    # print(eta_results)


    return {
        "battery_summary": battery_summary,
        "climate_profile": climate_profile,
        "chemistry_climate": chemistry_climate,
        "climate_summary": climate_summary,
        "chemistry_climate_summary": chemistry_climate_summary,
        "group_summaries": group_summaries,
        "eta_results": eta_results
    }
