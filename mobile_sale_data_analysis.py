"""
Mobile Sales Data Analysis (10 Questions)
Dataset: C:\\Users\\JDU\\Desktop\\bowl cafe\\vnd.openxmlformats-officedocument.spreadsheetml.sheet&rendition=1.xlsx

Answers:
1.  Mobile brand with the highest number of mobile models (and listings).
2.  Top 10 mobile models based on selling price.
3.  Average selling price of mobiles for each brand.
4.  Mobile brand offering the highest average discount.
5.  Mobile brands with the highest average customer rating & selling price comparison.
6.  Effect of storage capacity on average selling price across storage options.
7.  Mobile models with the highest discount amount & discount percentage of original price.
8.  Memory + Storage combination offering the best balance between selling price & rating.
9.  Top 10 best value-for-money mobile models (selling price, discount, storage,
    memory, rating) with Value Score methodology explanation.
10. Analysis of factors determining "Good Product" classification (price, discount,
    rating, memory, storage) and strongest relationships.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DATA_PATH = (
    r"C:\Users\JDU\Desktop\bowl cafe"
    r"\vnd.openxmlformats-officedocument.spreadsheetml.sheet&rendition=1.xlsx"
)
SHEET_NAME = "Sales"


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


def normalize_memory_to_gb(row: pd.Series) -> float:
    """
    Convert Memory values to GB cleanly.
    In the source Excel sheet, feature-phone MB values (e.g. 512 MB, 64 MB, 14 MB, 8 MB)
    had 'MB' stripped, leaving raw numbers on ultra-budget keypad phones (< 5,000).
    """
    val = row["Memory_Num"]
    if pd.isna(val):
        return np.nan
    if val > 18 or (val >= 4 and row["Selling Price"] < 5000):
        return round(val / 1024.0, 4)
    return float(val)


def normalize_storage_to_gb(row: pd.Series) -> float:
    """
    Convert Storage values to GB cleanly.
    Handles stripped units in the source sheet:
      - '1 TB' on flagship phones (>= 50,000) stored as 1 -> 1024 GB
      - Feature-phone MB values (e.g. 512 MB, 16 MB) on phones < 5,000 -> val / 1024 GB
    """
    val = row["Storage"]
    if pd.isna(val):
        return np.nan
    if val == 1 and row["Selling Price"] >= 50000:
        return 1024.0
    if val >= 16 and row["Selling Price"] < 5000:
        return round(val / 1024.0, 4)
    return float(val)


def load_and_clean_data(
    filepath: str = DATA_PATH, sheet_name: str = SHEET_NAME
) -> pd.DataFrame:
    """Load the Sales sheet from the Excel workbook and clean columns."""
    df = pd.read_excel(filepath, sheet_name=sheet_name, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]

    # Clean text columns (handles trailing spaces and numeric model names like Nokia 3.2)
    for col in ["Brands", "Models", "Colors", "Mobile"]:
        df[col] = df[col].astype(str).str.strip()

    # Clean numeric columns (Memory has 1 blank-space entry in raw sheet)
    df["Memory_Num"] = pd.to_numeric(df["Memory"], errors="coerce")
    for col in ["Storage", "Selling Price", "Original Price", "Discount", "Rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "R" in df.columns:
        df["R"] = pd.to_numeric(df["R"], errors="coerce")

    # Convert MB/TB-stripped memory & storage values to true GB for fair scoring & correlation
    df["Memory_GB"] = df.apply(normalize_memory_to_gb, axis=1)
    df["Storage_GB"] = df.apply(normalize_storage_to_gb, axis=1)

    # Discount percentage of original price
    df["Discount_Pct"] = np.where(
        df["Original Price"] > 0,
        (df["Discount"] / df["Original Price"]) * 100.0,
        0.0,
    ).round(2)

    return df


def print_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


# ---------------------------------------------------------------------------
# Question 1: Brand with Highest Number of Mobile Models
# ---------------------------------------------------------------------------
def q1_brand_most_models(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q1. Mobile Brand with the Highest Number of Mobile Models")
    res = (
        df.groupby("Brands", as_index=False)
        .agg(
            Total_Listings=("Models", "count"),
            Unique_Models=("Models", "nunique"),
        )
        .sort_values(by=["Total_Listings", "Unique_Models"], ascending=False)
        .reset_index(drop=True)
    )
    res["Listing_Share_%"] = ((res["Total_Listings"] / len(df)) * 100).round(2)

    top_listings = res.iloc[0]
    top_unique = res.sort_values(by="Unique_Models", ascending=False).iloc[0]
    print(
        f"Answer: {top_listings['Brands']} has the highest number of mobile models/listings "
        f"({top_listings['Total_Listings']} listings, {top_listings['Unique_Models']} unique models).\n"
    )
    if top_unique["Brands"] != top_listings["Brands"]:
        print(
            f"Note: By unique model names alone, {top_unique['Brands']} leads with "
            f"{top_unique['Unique_Models']} unique models.\n"
        )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 2: Top 10 Mobile Models by Selling Price
# ---------------------------------------------------------------------------
def q2_top_10_by_selling_price(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q2. Top 10 Mobile Models Based on Selling Price")
    print("(Deduplicated across color variants to show distinct model/spec configurations)\n")
    dedup = (
        df.sort_values(by=["Selling Price", "Rating"], ascending=[False, False])
        .drop_duplicates(subset=["Brands", "Models", "Memory_Num", "Storage", "Selling Price"])
    )
    top10 = (
        dedup[
            [
                "Brands",
                "Models",
                "Memory_GB",
                "Storage_GB",
                "Selling Price",
                "Original Price",
                "Rating",
            ]
        ]
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 3: Average Selling Price per Brand
# ---------------------------------------------------------------------------
def q3_avg_selling_price_per_brand(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q3. Average Selling Price of Mobiles for Each Brand")
    res = (
        df.groupby("Brands", as_index=False)
        .agg(
            Listings=("Selling Price", "count"),
            Avg_Selling_Price=("Selling Price", lambda s: round(s.mean(), 2)),
            Median_Selling_Price=("Selling Price", lambda s: round(s.median(), 2)),
            Min_Price=("Selling Price", "min"),
            Max_Price=("Selling Price", "max"),
        )
        .sort_values(by="Avg_Selling_Price", ascending=False)
        .reset_index(drop=True)
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 4: Brand Offering Highest Average Discount
# ---------------------------------------------------------------------------
def q4_brand_highest_avg_discount(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q4. Mobile Brand Offering the Highest Average Discount")
    res = (
        df.groupby("Brands", as_index=False)
        .agg(
            Listings=("Discount", "count"),
            Avg_Discount=("Discount", lambda s: round(s.mean(), 2)),
            Avg_Discount_Pct=("Discount_Pct", lambda s: round(s.mean(), 2)),
            Max_Discount=("Discount", "max"),
            Pct_Items_Discounted=("Discount", lambda s: round((s > 0).mean() * 100, 2)),
        )
        .sort_values(by="Avg_Discount", ascending=False)
        .reset_index(drop=True)
    )
    top_amt = res.iloc[0]
    top_pct = res.sort_values(by="Avg_Discount_Pct", ascending=False).iloc[0]
    print(
        f"Highest Average Discount (Amount): {top_amt['Brands']} "
        f"(Avg Discount: {top_amt['Avg_Discount']:,.2f}, Avg Discount %: {top_amt['Avg_Discount_Pct']}%)\n"
        f"Highest Average Discount (%)     : {top_pct['Brands']} "
        f"(Avg Discount %: {top_pct['Avg_Discount_Pct']}%, Avg Discount: {top_pct['Avg_Discount']:,.2f})\n"
    )
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------------------
# Question 5: Brands with Highest Avg Customer Rating & Selling Price Comparison
# ---------------------------------------------------------------------------
def q5_highest_rating_brands_and_price(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q5. Highest Rated Mobile Brands & Selling Price Comparison")
    res = (
        df.groupby("Brands", as_index=False)
        .agg(
            Listings=("Rating", "count"),
            Avg_Rating=("Rating", lambda s: round(s.mean(), 3)),
            Avg_Selling_Price=("Selling Price", lambda s: round(s.mean(), 2)),
            Median_Selling_Price=("Selling Price", lambda s: round(s.median(), 2)),
        )
        .sort_values(by=["Avg_Rating", "Avg_Selling_Price"], ascending=[False, False])
        .reset_index(drop=True)
    )
    res.insert(0, "Rank", res.index + 1)

    overall_avg_price = df["Selling Price"].mean()
    corr_brand = res["Avg_Rating"].corr(res["Avg_Selling_Price"])

    print(res.to_string(index=False))
    top3 = res.head(3)
    print(
        f"\nPrice Comparison Insight:\n"
        f"  - Overall dataset average selling price: {overall_avg_price:,.2f}\n"
        f"  - Top 3 rated brands ({', '.join(top3['Brands'].tolist())}) have an average\n"
        f"    price of {top3['Avg_Selling_Price'].mean():,.2f} — significantly above average.\n"
        f"  - Brand-level correlation between Avg Rating and Avg Selling Price: {corr_brand:.3f}\n"
        f"    (higher-rated brands tend to be positioned in premium price segments, though\n"
        f"    value brands like IQOO, POCO, and realme achieve strong 4.3-4.4 ratings at much lower prices)."
    )
    return res


# ---------------------------------------------------------------------------
# Question 6: Effect of Storage Capacity on Average Selling Price
# ---------------------------------------------------------------------------
def q6_storage_vs_selling_price(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q6. Effect of Storage Capacity on Average Selling Price")
    standard_tiers = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

    all_storage = (
        df.groupby("Storage_GB", as_index=False)
        .agg(
            Listings=("Selling Price", "count"),
            Avg_Selling_Price=("Selling Price", lambda s: round(s.mean(), 2)),
            Median_Selling_Price=("Selling Price", lambda s: round(s.median(), 2)),
            Avg_Rating=("Rating", lambda s: round(s.mean(), 2)),
        )
        .sort_values(by="Storage_GB")
        .reset_index(drop=True)
    )

    std_df = all_storage[all_storage["Storage_GB"].isin(standard_tiers)].copy()
    std_df["Price_Jump_vs_Prev_%"] = (
        std_df["Avg_Selling_Price"].pct_change() * 100
    ).round(2)

    print("Standard Storage Capacity Tiers (GB; 1024 GB = 1 TB):")
    print(std_df.to_string(index=False))

    non_std = all_storage[~all_storage["Storage_GB"].isin(standard_tiers)]
    if not non_std.empty:
        print("\nOther / Sub-GB (MB) & Non-Standard Storage Entries:")
        print(non_std.to_string(index=False))

    corr_std = df[df["Storage_GB"].isin(standard_tiers)]["Storage_GB"].corr(
        df[df["Storage_GB"].isin(standard_tiers)]["Selling Price"]
    )
    print(
        f"\nInsight: Storage capacity shows a strong positive correlation with Selling Price "
        f"(r = {corr_std:.3f}). Higher storage tiers (128 GB, 256 GB, 512 GB, 1 TB) command sharply\n"
        f"higher average prices than entry tiers (16 GB, 32 GB, 64 GB)."
    )
    return std_df


# ---------------------------------------------------------------------------
# Question 7: Mobile Models with Highest Discount Amount & Discount %
# ---------------------------------------------------------------------------
def q7_highest_discount_models(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q7. Mobile Models with Highest Discount Amount & Discount Percentage")
    print("(Deduplicated across identical color variants)\n")
    dedup = (
        df.sort_values(by=["Discount", "Discount_Pct"], ascending=[False, False])
        .drop_duplicates(
            subset=["Brands", "Models", "Memory_Num", "Storage", "Original Price", "Selling Price"]
        )
    )
    top10 = (
        dedup[
            [
                "Brands",
                "Models",
                "Memory_GB",
                "Storage",
                "Original Price",
                "Selling Price",
                "Discount",
                "Discount_Pct",
            ]
        ]
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)

    best = top10.iloc[0]
    print(
        f"Highest Discount Model: {best['Brands']} {best['Models']} "
        f"(Discount: {best['Discount']:,.0f}, which is {best['Discount_Pct']}% off "
        f"its original price of {best['Original Price']:,.0f}).\n"
    )
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 8: Best Memory & Storage Combination (Price vs Rating Balance)
# ---------------------------------------------------------------------------
def q8_best_memory_storage_balance(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q8. Best Memory & Storage Combination (Selling Price vs Rating Balance)")
    valid = df.dropna(subset=["Memory_GB", "Storage_GB"]).copy()
    valid = valid[(valid["Memory_GB"] >= 1) & (valid["Storage_GB"] >= 8)].copy()
    valid["Combo"] = (
        valid["Memory_GB"].map(lambda x: f"{x:g}GB RAM")
        + " + "
        + valid["Storage_GB"].map(lambda x: f"{int(x)}GB Storage")
    )

    combos = (
        valid.groupby(["Combo", "Memory_GB", "Storage_GB"], as_index=False)
        .agg(
            Listings=("Selling Price", "count"),
            Avg_Selling_Price=("Selling Price", "mean"),
            Median_Selling_Price=("Selling Price", "median"),
            Avg_Rating=("Rating", "mean"),
        )
    )
    # Keep statistically meaningful combinations (>= 15 listings)
    combos = combos[combos["Listings"] >= 15].copy()

    # Balance Score (0-100): 50% Lower Selling Price (log-scaled) + 50% Higher Customer Rating
    combos["Price_Score"] = min_max_scale(np.log1p(combos["Avg_Selling_Price"]), invert=True)
    combos["Rating_Score"] = min_max_scale(combos["Avg_Rating"])
    combos["Balance_Score"] = (
        0.50 * combos["Price_Score"] + 0.50 * combos["Rating_Score"]
    ).round(2)

    for col in ["Avg_Selling_Price", "Median_Selling_Price", "Price_Score", "Rating_Score"]:
        combos[col] = combos[col].round(2)
    combos["Avg_Rating"] = combos["Avg_Rating"].round(3)

    ranked = (
        combos.sort_values(by="Balance_Score", ascending=False)
        .reset_index(drop=True)
    )
    ranked.insert(0, "Rank", ranked.index + 1)

    best = ranked.iloc[0]
    print(
        "Method: Evaluated all Memory + Storage combinations with >= 15 listings using\n"
        "        Balance Score = 50% InvNorm(log(Avg Price)) + 50% Norm(Avg Rating).\n\n"
        f"Best Balanced Combination: {best['Combo']} (Score: {best['Balance_Score']}/100)\n"
        f"  - Avg Selling Price: {best['Avg_Selling_Price']:,.2f} | Avg Rating: {best['Avg_Rating']} "
        f"| Listings: {best['Listings']}\n"
    )
    display_cols = [
        "Rank",
        "Combo",
        "Listings",
        "Avg_Selling_Price",
        "Avg_Rating",
        "Price_Score",
        "Rating_Score",
        "Balance_Score",
    ]
    print(ranked[display_cols].head(15).to_string(index=False))
    return ranked[display_cols]


# ---------------------------------------------------------------------------
# Question 9: Top 10 Best Value-for-Money Mobile Models (Custom Value Score)
# ---------------------------------------------------------------------------
def q9_top_10_value_for_money(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q9. Top 10 Best Value-for-Money Mobile Models (Custom Value Score)")
    print(
        "Value Score Calculation (0-100, Higher = Better Value for Money):\n"
        "  Each of the 5 factors is Min-Max normalized to a 0-100 scale:\n"
        "    1. Selling Price (30%, Inverted log-scale): Lower price earns higher value.\n"
        "    2. Customer Rating (25%): Higher user satisfaction earns higher value.\n"
        "    3. Discount % (15%): Larger percentage savings off original price earn higher value.\n"
        "    4. Storage GB (15%, log-scale): Larger storage capacity (with TB/MB normalized to GB).\n"
        "    5. Memory GB (15%, log-scale): Larger RAM in GB (with MB feature-phone values normalized to GB).\n"
        "  Formula:\n"
        "    Value Score = 0.30*InvNorm(log(Selling Price)) + 0.25*Norm(Rating)\n"
        "                + 0.15*Norm(Discount_%) + 0.15*Norm(log(Storage_GB)) + 0.15*Norm(log(Memory_GB))\n"
    )

    work = df.dropna(subset=["Memory_GB", "Storage_GB", "Selling Price", "Rating"]).copy()
    work = work[(work["Discount"] >= 0) & (work["Selling Price"] > 0)].copy()

    # Use log-scaled Storage_GB & Memory_GB so flagship 1TB outliers don't squash mid-range 128/256GB tiers
    work["Value_Score"] = (
        0.30 * min_max_scale(np.log1p(work["Selling Price"]), invert=True)
        + 0.25 * min_max_scale(work["Rating"])
        + 0.15 * min_max_scale(work["Discount_Pct"])
        + 0.15 * min_max_scale(np.log1p(work["Storage_GB"]))
        + 0.15 * min_max_scale(np.log1p(work["Memory_GB"]))
    ).round(2)

    # Keep the best-value variant per unique (Brands, Models) so top 10 shows 10 distinct models
    work = (
        work.sort_values(by=["Value_Score", "Rating"], ascending=[False, False])
        .drop_duplicates(subset=["Brands", "Models"])
        .copy()
    )

    cols = [
        "Brands",
        "Models",
        "Memory_GB",
        "Storage_GB",
        "Selling Price",
        "Discount",
        "Discount_Pct",
        "Rating",
        "Value_Score",
    ]
    top10 = (
        work[cols]
        .sort_values(by="Value_Score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 10: Factors Determining "Good Product" Classification
# ---------------------------------------------------------------------------
def q10_good_product_factor_analysis(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q10. Analysis of Factors Determining 'Good Product' Classification")
    work = df.copy()

    # Use literal 'Good Product' column if present; otherwise derive from sheet's R (=CEILING(Rating,1))
    if "Good Product" in work.columns:
        work["Good_Product"] = (
            work["Good Product"].astype(str).str.lower().isin(["1", "yes", "true", "good", "good product"])
        ).astype(int)
        definition_note = "Used existing 'Good Product' column in dataset."
    else:
        work["Good_Product"] = (work["R"] == 5).astype(int) if "R" in work.columns else (work["Rating"] > 4.0).astype(int)
        definition_note = (
            "Dataset has no literal 'Good Product' column; the 'Sales' sheet includes\n"
            "column R = CEILING(Rating, 1). Here 'Good Product' is defined as R == 5 (Rating > 4.0),\n"
            f"which classifies {work['Good_Product'].sum()} of {len(work)} mobiles "
            f"({work['Good_Product'].mean() * 100:.1f}%) as Good Products."
        )

    print(f"Definition Note: {definition_note}\n")

    factors = [
        "Rating",
        "Selling Price",
        "Original Price",
        "Discount",
        "Discount_Pct",
        "Memory_GB",
        "Storage_GB",
    ]

    rows = []
    for col in factors:
        subset = work[[col, "Good_Product"]].dropna()
        mean_good = subset[subset["Good_Product"] == 1][col].mean()
        mean_not_good = subset[subset["Good_Product"] == 0][col].mean()
        pearson_r = subset[col].corr(subset["Good_Product"], method="pearson")
        spearman_r = subset[col].rank().corr(subset["Good_Product"].rank())
        rows.append(
            {
                "Factor": col,
                "Avg_Good_Product": round(mean_good, 2),
                "Avg_Not_Good": round(mean_not_good, 2),
                "Pearson_Corr": round(pearson_r, 4),
                "Spearman_Corr": round(spearman_r, 4),
                "Abs_Spearman": round(abs(spearman_r), 4),
            }
        )

    factor_df = (
        pd.DataFrame(rows)
        .sort_values(by="Abs_Spearman", ascending=False)
        .drop(columns=["Abs_Spearman"])
        .reset_index(drop=True)
    )
    print("Factor Relationship Strength with 'Good Product' (Ranked by |Spearman Corr|):")
    print(factor_df.to_string(index=False))

    # Good Product rate by Selling Price tier
    work["Price_Tier"] = pd.cut(
        work["Selling Price"],
        bins=[0, 10000, 20000, 40000, float("inf")],
        labels=["Budget (<=10k)", "Mid-Range (10k-20k)", "Upper Mid (20k-40k)", "Premium (>40k)"],
    )
    tier_summary = (
        work.groupby("Price_Tier", observed=False, as_index=False)
        .agg(
            Listings=("Good_Product", "count"),
            Good_Product_Rate_Pct=("Good_Product", lambda s: round(s.mean() * 100, 2)),
            Avg_Rating=("Rating", lambda s: round(s.mean(), 2)),
            Avg_Storage=("Storage", lambda s: round(s.mean(), 1)),
        )
    )
    print("\nGood Product Rate by Price Tier:")
    print(tier_summary.to_string(index=False))

    non_rating = factor_df[factor_df["Factor"] != "Rating"]
    strongest_non_rating = non_rating.iloc[0]
    second_non_rating = non_rating.iloc[1]
    weakest = non_rating.iloc[-1]
    print(
        "\nKey Takeaways:\n"
        f"  1. Customer Rating has the strongest direct relationship with Good Product "
        f"(Spearman r = {factor_df.iloc[0]['Spearman_Corr']:.3f}).\n"
        f"  2. Among product/pricing features, {strongest_non_rating['Factor']} "
        f"(Spearman r = {strongest_non_rating['Spearman_Corr']:.3f}) and "
        f"{second_non_rating['Factor']} (Spearman r = {second_non_rating['Spearman_Corr']:.3f}) "
        f"show the strongest positive relationships with Good Product status.\n"
        f"  3. {weakest['Factor']} has the weakest relationship (Spearman r = {weakest['Spearman_Corr']:.3f}),\n"
        "     showing that heavy discounting alone does not make a phone a 'Good Product'—\n"
        "     higher hardware specs (Storage & RAM) and higher price segments drive higher ratings."
    )
    return factor_df


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_and_clean_data(DATA_PATH, SHEET_NAME)
    print(
        f"Loaded {len(df)} mobile listings across {df['Brands'].nunique()} brands "
        f"and {df['Models'].nunique()} unique model names."
    )

    q1_brand_most_models(df)
    q2_top_10_by_selling_price(df)
    q3_avg_selling_price_per_brand(df)
    q4_brand_highest_avg_discount(df)
    q5_highest_rating_brands_and_price(df)
    q6_storage_vs_selling_price(df)
    q7_highest_discount_models(df)
    q8_best_memory_storage_balance(df)
    q9_top_10_value_for_money(df)
    q10_good_product_factor_analysis(df)


if __name__ == "__main__":
    main()
