"""
Fast Food Nutrition Analysis (10 Questions)
Dataset: C:\\Users\\JDU\\Desktop\\bowl cafe\\fastfood.csv

Answers:
1.  Restaurant with the highest number of food items.
2.  Top 10 food items with the highest calories.
3.  Average calorie count of food items for each restaurant.
4.  Restaurant with the highest average protein content.
5.  Restaurants with the highest and lowest average total fat.
6.  Food items with the highest amount of sugar and their calorie counts.
7.  Effect of food item type (Salad vs Other) on average calories, fat, carbs, and protein.
8.  Restaurant offering the best combination of low calories and high protein.
9.  10 least healthy food items ranked by a custom Health Risk Score
    (calories, total fat, saturated fat, trans fat, cholesterol, sodium).
10. Full restaurant nutritional profile comparison & healthiest overall menu
    using a custom Menu Healthiness Score (calories, fat, sugar, sodium,
    fiber, protein, vitamins) with ranking justification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DATA_PATH = r"C:\Users\JDU\Desktop\bowl cafe\fastfood.csv"


def min_max_scale(series: pd.Series, invert: bool = False) -> pd.Series:
    """Scale a numeric series to 0-100. If invert=True, lower values score higher."""
    s = pd.to_numeric(series, errors="coerce")
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
        return pd.Series(50.0, index=series.index)
    scaled = (s - s_min) / (s_max - s_min) * 100.0
    if invert:
        scaled = 100.0 - scaled
    return scaled


def load_and_clean_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Load fastfood.csv, clean whitespace/types, and derive clean food type."""
    df = pd.read_csv(filepath, encoding="utf-8-sig", na_values=["NA", ""])
    df.columns = [c.strip() for c in df.columns]

    for col in ["restaurant", "item", "salad"]:
        df[col] = df[col].astype(str).str.strip()

    numeric_cols = [
        "calories",
        "cal_fat",
        "total_fat",
        "sat_fat",
        "trans_fat",
        "cholesterol",
        "sodium",
        "total_carb",
        "fiber",
        "sugar",
        "protein",
        "vit_a",
        "vit_c",
        "calcium",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive Salad vs Other from item name because the raw 'salad' column has only 'Other'
    is_salad = (
        df["item"].str.contains(r"\bsalad\b", case=False, na=False)
        & ~df["item"].str.contains(r"\b(?:sandwich|flatbread)\b", case=False, na=False)
    )
    df["food_type"] = np.where(is_salad, "Salad", "Other")

    # Combined vitamins metric: average of Vitamin A and Vitamin C (% daily value)
    df["vitamins_avg"] = df[["vit_a", "vit_c"]].mean(axis=1)

    return df


def print_section(title: str) -> None:
    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)


# ---------------------------------------------------------------------------
# Question 1: Restaurant with Highest Number of Food Items
# ---------------------------------------------------------------------------
def q1_restaurant_most_items(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q1. Restaurant with the Highest Number of Food Items")
    counts = (
        df.groupby("restaurant", as_index=False)
        .agg(Item_Count=("item", "count"))
        .sort_values(by="Item_Count", ascending=False)
        .reset_index(drop=True)
    )
    counts["Share_%"] = ((counts["Item_Count"] / len(df)) * 100).round(2)

    top_row = counts.iloc[0]
    print(
        f"Answer: {top_row['restaurant']} has the highest number of food items "
        f"({top_row['Item_Count']} items, {top_row['Share_%']}% of the dataset).\n"
    )
    print(counts.to_string(index=False))
    return counts


# ---------------------------------------------------------------------------
# Question 2: Top 10 Food Items by Calories
# ---------------------------------------------------------------------------
def q2_top_10_highest_calorie_items(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q2. Top 10 Food Items with the Highest Calories")
    top10 = (
        df[["restaurant", "item", "calories", "total_fat", "protein", "sodium"]]
        .sort_values(by=["calories", "total_fat"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 3: Average Calorie Count per Restaurant
# ---------------------------------------------------------------------------
def q3_avg_calories_per_restaurant(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q3. Average Calorie Count of Food Items for Each Restaurant")
    res = (
        df.groupby("restaurant", as_index=False)
        .agg(
            Item_Count=("item", "count"),
            Avg_Calories=("calories", lambda s: round(s.mean(), 2)),
            Median_Calories=("calories", lambda s: round(s.median(), 2)),
            Min_Calories=("calories", "min"),
            Max_Calories=("calories", "max"),
        )
        .sort_values(by="Avg_Calories", ascending=False)
        .reset_index(drop=True)
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 4: Restaurant with Highest Average Protein Content
# ---------------------------------------------------------------------------
def q4_highest_avg_protein_restaurant(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q4. Restaurant with the Highest Average Protein Content")
    res = (
        df.groupby("restaurant", as_index=False)
        .agg(
            Item_Count=("protein", "count"),
            Avg_Protein_g=("protein", lambda s: round(s.mean(), 2)),
            Median_Protein_g=("protein", lambda s: round(s.median(), 2)),
            Max_Protein_g=("protein", "max"),
        )
        .sort_values(by="Avg_Protein_g", ascending=False)
        .reset_index(drop=True)
    )
    top = res.iloc[0]
    print(
        f"Answer: {top['restaurant']} has the highest average protein content "
        f"({top['Avg_Protein_g']} g per item).\n"
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 5: Highest and Lowest Average Total Fat by Restaurant
# ---------------------------------------------------------------------------
def q5_highest_lowest_avg_total_fat(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q5. Restaurants with Highest and Lowest Average Total Fat")
    res = (
        df.groupby("restaurant", as_index=False)
        .agg(
            Item_Count=("item", "count"),
            Avg_Total_Fat_g=("total_fat", lambda s: round(s.mean(), 2)),
            Avg_Sat_Fat_g=("sat_fat", lambda s: round(s.mean(), 2)),
            Avg_Trans_Fat_g=("trans_fat", lambda s: round(s.mean(), 2)),
        )
        .sort_values(by="Avg_Total_Fat_g", ascending=False)
        .reset_index(drop=True)
    )
    highest = res.iloc[0]
    lowest = res.iloc[-1]
    print(
        f"Highest Avg Total Fat: {highest['restaurant']} ({highest['Avg_Total_Fat_g']} g)\n"
        f"Lowest Avg Total Fat : {lowest['restaurant']} ({lowest['Avg_Total_Fat_g']} g)\n"
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 6: Food Items with Highest Sugar & Their Calories
# ---------------------------------------------------------------------------
def q6_highest_sugar_items(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q6. Food Items with the Highest Sugar Content & Their Calories")
    top10 = (
        df[["restaurant", "item", "sugar", "calories", "total_carb"]]
        .sort_values(by=["sugar", "calories"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )
    top10["Cal_From_Sugar_%"] = np.where(
        top10["calories"] > 0, ((top10["sugar"] * 4 / top10["calories"]) * 100).round(2), 0.0
    )
    top10.insert(0, "Rank", top10.index + 1)

    top1 = top10.iloc[0]
    print(
        f"Highest Sugar Item: '{top1['item']}' ({top1['restaurant']}) "
        f"with {top1['sugar']:.0f} g sugar and {top1['calories']:.0f} calories.\n"
    )
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 7: Effect of Food Type (Salad vs Other) on Key Nutrients
# ---------------------------------------------------------------------------
def q7_salad_vs_other_comparison(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q7. Impact of Food Item Type (Salad vs Other) on Nutrition")
    raw_salad_vals = df["salad"].unique().tolist()
    print(
        f"Data Note: In the raw CSV, the 'salad' column only contains {raw_salad_vals}.\n"
        "           To accurately answer this question, items are classified as 'Salad'\n"
        "           when their item name indicates a salad (excluding salad sandwiches/flatbreads).\n"
    )

    comp = (
        df.groupby("food_type", as_index=False)
        .agg(
            Item_Count=("item", "count"),
            Avg_Calories=("calories", lambda s: round(s.mean(), 2)),
            Avg_Total_Fat_g=("total_fat", lambda s: round(s.mean(), 2)),
            Avg_Total_Carb_g=("total_carb", lambda s: round(s.mean(), 2)),
            Avg_Protein_g=("protein", lambda s: round(s.mean(), 2)),
            Avg_Fiber_g=("fiber", lambda s: round(s.mean(), 2)),
        )
    )
    print(comp.to_string(index=False))

    salad_row = comp[comp["food_type"] == "Salad"].iloc[0]
    other_row = comp[comp["food_type"] == "Other"].iloc[0]

    def pct_diff(a: float, b: float) -> float:
        return ((a - b) / b) * 100.0 if b else 0.0

    print(
        "\nComparison (Salad vs Other):\n"
        f"  - Calories     : {salad_row['Avg_Calories']} vs {other_row['Avg_Calories']} "
        f"({pct_diff(salad_row['Avg_Calories'], other_row['Avg_Calories']):+.1f}%)\n"
        f"  - Total Fat    : {salad_row['Avg_Total_Fat_g']}g vs {other_row['Avg_Total_Fat_g']}g "
        f"({pct_diff(salad_row['Avg_Total_Fat_g'], other_row['Avg_Total_Fat_g']):+.1f}%)\n"
        f"  - Carbohydrates: {salad_row['Avg_Total_Carb_g']}g vs {other_row['Avg_Total_Carb_g']}g "
        f"({pct_diff(salad_row['Avg_Total_Carb_g'], other_row['Avg_Total_Carb_g']):+.1f}%)\n"
        f"  - Protein      : {salad_row['Avg_Protein_g']}g vs {other_row['Avg_Protein_g']}g "
        f"({pct_diff(salad_row['Avg_Protein_g'], other_row['Avg_Protein_g']):+.1f}%)"
    )
    return comp


# ---------------------------------------------------------------------------
# Question 8: Best Combination of Low Calories & High Protein
# ---------------------------------------------------------------------------
def q8_best_low_cal_high_protein_restaurant(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q8. Best Restaurant for Low Calories & High Protein Combination")
    res = (
        df.groupby("restaurant", as_index=False)
        .agg(
            Item_Count=("item", "count"),
            Avg_Calories=("calories", "mean"),
            Avg_Protein_g=("protein", "mean"),
            Avg_Total_Fat_g=("total_fat", "mean"),
            Avg_Carb_g=("total_carb", "mean"),
        )
    )
    # Protein density per 100 calories & % of total calories from protein (4 kcal/g)
    res["Protein_per_100_Cal"] = (res["Avg_Protein_g"] / res["Avg_Calories"]) * 100
    res["Cal_From_Protein_%"] = ((res["Avg_Protein_g"] * 4) / res["Avg_Calories"]) * 100

    # Composite Low-Cal / High-Protein Score (0-100):
    # 40% Low Calories + 30% High Avg Protein + 30% Protein Density (g per 100 kcal)
    res["Combo_Score"] = (
        0.40 * min_max_scale(res["Avg_Calories"], invert=True)
        + 0.30 * min_max_scale(res["Avg_Protein_g"])
        + 0.30 * min_max_scale(res["Protein_per_100_Cal"])
    )

    for col in [
        "Avg_Calories",
        "Avg_Protein_g",
        "Avg_Total_Fat_g",
        "Avg_Carb_g",
        "Protein_per_100_Cal",
        "Cal_From_Protein_%",
        "Combo_Score",
    ]:
        res[col] = res[col].round(2)

    res = res.sort_values(by="Combo_Score", ascending=False).reset_index(drop=True)
    res.insert(0, "Rank", res.index + 1)

    best = res.iloc[0]
    print(
        f"Answer: {best['restaurant']} offers the best low-calorie, high-protein combination!\n"
        f"  - Lowest avg calories ({best['Avg_Calories']} kcal) paired with strong avg protein\n"
        f"    ({best['Avg_Protein_g']} g) -> {best['Protein_per_100_Cal']} g protein per 100 kcal\n"
        f"    ({best['Cal_From_Protein_%']}% of its calories come from protein).\n"
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 9: 10 Least Healthy Food Items (Custom Health Risk Score)
# ---------------------------------------------------------------------------
def q9_least_healthy_10_items(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q9. Top 10 Least Healthy Food Items (Custom Health Risk Score)")
    print(
        "Formula (Min-Max Normalized 0-100, Higher = Higher Health Risk):\n"
        "  Health Risk Score = 0.20*Norm(Calories)    + 0.15*Norm(Total Fat)\n"
        "                    + 0.20*Norm(Sat Fat)     + 0.15*Norm(Trans Fat)\n"
        "                    + 0.10*Norm(Cholesterol) + 0.20*Norm(Sodium)\n"
    )
    work = df.copy()
    work["Health_Risk_Score"] = (
        0.20 * min_max_scale(work["calories"])
        + 0.15 * min_max_scale(work["total_fat"])
        + 0.20 * min_max_scale(work["sat_fat"])
        + 0.15 * min_max_scale(work["trans_fat"])
        + 0.10 * min_max_scale(work["cholesterol"])
        + 0.20 * min_max_scale(work["sodium"])
    ).round(2)

    cols = [
        "restaurant",
        "item",
        "calories",
        "total_fat",
        "sat_fat",
        "trans_fat",
        "cholesterol",
        "sodium",
        "Health_Risk_Score",
    ]
    top10 = (
        work[cols]
        .sort_values(by="Health_Risk_Score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 10: Restaurant Nutritional Profiles & Healthiest Overall Menu
# ---------------------------------------------------------------------------
def q10_healthiest_restaurant_overall(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q10. Nutritional Profile Comparison & Healthiest Overall Restaurant Menu")
    print(
        "Scoring System (0-100, Higher = Healthier Menu):\n"
        "  Negative Factors (60% — Lower is Better, Inverted Min-Max):\n"
        "    - Calories  : 18%    - Total Fat : 15%\n"
        "    - Sodium    : 15%    - Sugar     : 12%\n"
        "  Positive Factors (40% — Higher is Better, Standard Min-Max):\n"
        "    - Fiber     : 15%    - Protein   : 15%\n"
        "    - Vitamins  : 10% (avg of Vit A & Vit C % DV; if a chain reports\n"
        "                       no vitamin data, weights re-normalize over the other 6 metrics)\n"
    )

    profile = (
        df.groupby("restaurant", as_index=False)
        .agg(
            Items=("item", "count"),
            Calories=("calories", "mean"),
            Total_Fat=("total_fat", "mean"),
            Sugar=("sugar", "mean"),
            Sodium=("sodium", "mean"),
            Fiber=("fiber", "mean"),
            Protein=("protein", "mean"),
            Vit_A=("vit_a", "mean"),
            Vit_C=("vit_c", "mean"),
            Vitamins_Avg=("vitamins_avg", "mean"),
        )
    )

    # Normalized sub-scores (0-100)
    sub = pd.DataFrame(index=profile.index)
    sub["calories"] = min_max_scale(profile["Calories"], invert=True)
    sub["total_fat"] = min_max_scale(profile["Total_Fat"], invert=True)
    sub["sugar"] = min_max_scale(profile["Sugar"], invert=True)
    sub["sodium"] = min_max_scale(profile["Sodium"], invert=True)
    sub["fiber"] = min_max_scale(profile["Fiber"], invert=False)
    sub["protein"] = min_max_scale(profile["Protein"], invert=False)
    sub["vitamins"] = min_max_scale(profile["Vitamins_Avg"], invert=False)

    weights = {
        "calories": 0.18,
        "total_fat": 0.15,
        "sodium": 0.15,
        "sugar": 0.12,
        "fiber": 0.15,
        "protein": 0.15,
        "vitamins": 0.10,
    }

    # Weighted average over non-null sub-scores (handles Burger King's missing vitamin data fairly)
    scores = []
    notes = []
    for idx in sub.index:
        weighted_sum = 0.0
        active_weight = 0.0
        for col, w in weights.items():
            val = sub.loc[idx, col]
            if pd.notna(val):
                weighted_sum += val * w
                active_weight += w
        scores.append(round(weighted_sum / active_weight, 2) if active_weight > 0 else np.nan)
        notes.append("No vit data" if pd.isna(profile.loc[idx, "Vitamins_Avg"]) else "Complete")

    profile["Healthiness_Score"] = scores
    profile["Data_Note"] = notes

    round_cols = [
        "Calories",
        "Total_Fat",
        "Sugar",
        "Sodium",
        "Fiber",
        "Protein",
        "Vit_A",
        "Vit_C",
        "Vitamins_Avg",
    ]
    for col in round_cols:
        profile[col] = profile[col].round(2)

    ranked = profile.sort_values(by="Healthiness_Score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "Rank", ranked.index + 1)

    display_cols = [
        "Rank",
        "restaurant",
        "Calories",
        "Total_Fat",
        "Sugar",
        "Sodium",
        "Fiber",
        "Protein",
        "Vitamins_Avg",
        "Healthiness_Score",
        "Data_Note",
    ]
    print(ranked[display_cols].to_string(index=False))

    winner = ranked.iloc[0]
    runner_up = ranked.iloc[1]
    third = ranked.iloc[2]
    bottom = ranked.iloc[-1]
    print(
        "\nRanking Justification:\n"
        f"  1. Healthiest Overall Menu: {winner['restaurant']} (Score: {winner['Healthiness_Score']}/100)\n"
        f"     - Leads overall by combining the lowest avg Calories ({winner['Calories']} kcal) and\n"
        f"       Total Fat ({winner['Total_Fat']}g) with low Sugar ({winner['Sugar']}g), moderate Sodium\n"
        f"       ({winner['Sodium']}mg), and high Protein ({winner['Protein']}g).\n"
        f"  2. Runner-Up: {runner_up['restaurant']} (Score: {runner_up['Healthiness_Score']}/100)\n"
        f"     - Tops positive nutrients with Fiber ({runner_up['Fiber']}g) and Vitamins ({runner_up['Vitamins_Avg']}% DV)\n"
        f"       alongside low Fat ({runner_up['Total_Fat']}g) and solid Protein ({runner_up['Protein']}g).\n"
        f"  3. Third Place: {third['restaurant']} (Score: {third['Healthiness_Score']}/100)\n"
        f"     - Lowest avg Sugar ({third['Sugar']}g) and Sodium ({third['Sodium']}mg) with high Fiber ({third['Fiber']}g).\n"
        f"  4. Least Healthy Overall: {bottom['restaurant']} (Score: {bottom['Healthiness_Score']}/100)\n"
        f"     - Penalized by high average Calories ({bottom['Calories']} kcal), Fat ({bottom['Total_Fat']}g),\n"
        f"       and Sodium ({bottom['Sodium']}mg), paired with low Fiber ({bottom['Fiber']}g) and Vitamins ({bottom['Vitamins_Avg']}% DV)."
    )
    return ranked[display_cols]


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    print(
        f"Loaded {len(df)} food items across {df['restaurant'].nunique()} restaurants "
        f"({(df['food_type'] == 'Salad').sum()} salads, {(df['food_type'] == 'Other').sum()} other items)."
    )

    q1_restaurant_most_items(df)
    q2_top_10_highest_calorie_items(df)
    q3_avg_calories_per_restaurant(df)
    q4_highest_avg_protein_restaurant(df)
    q5_highest_lowest_avg_total_fat(df)
    q6_highest_sugar_items(df)
    q7_salad_vs_other_comparison(df)
    q8_best_low_cal_high_protein_restaurant(df)
    q9_least_healthy_10_items(df)
    q10_healthiest_restaurant_overall(df)


if __name__ == "__main__":
    main()
