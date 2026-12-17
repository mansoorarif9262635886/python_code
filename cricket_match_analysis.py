"""
Cricket Match Analysis (10 Questions)
Dataset: C:\\Users\\JDU\\Desktop\\bowl cafe\\teams_clean.csv

Answers:
1.  Top 10 batsmen by total runs scored across all matches.
2.  Top 10 players with highest strike rate (minimum 50 balls faced).
3.  Player with the most fours (4s) and player with the most sixes (6s).
4.  Team with the highest number of match wins and total wins.
5.  Highest run scorer for each match (Player, Team, Opponent, Date, Runs).
6.  Chasing vs Batting First performance comparison (average runs, win rate, etc.).
7.  Top 10 bowlers by total wickets taken (extracted from Dismissal) and
    estimated economy rates (note: dataset has no individual overs/runs conceded).
8.  Top players by boundary runs (4s & 6s) and strike rate comparison vs others.
9.  Custom Player Performance Score (runs, SR, 4s, 6s, balls faced) -> Top 20 batsmen.
10. Combined batting & bowling data -> Top 10 all-rounders using a custom
    Match Impact Score (runs, wickets, SR, economy rate, boundaries, match result).
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd


DATA_PATH = r"C:\Users\JDU\Desktop\bowl cafe\teams_clean.csv"


# ---------------------------------------------------------------------------
# Data Cleaning & Normalization Helpers
# ---------------------------------------------------------------------------
TEAM_NAME_MAP = {
    "Netherland": "Netherlands",
    "Zimbawe": "Zimbabwe",
    "Afganistan": "Afghanistan",
}

# Fixes text artifacts in the source CSV and merges abbreviated / full names
PLAYER_NAME_FIXES = {
    "RavIndiara": "Ravindra",
    "MilIndia": "Milind",
    "LorCanada": "Lorcan",
    "KamIndiau": "Kamindu",
    "WanIndiau": "Wanindu",
    "JatIndiaer": "Jatinder",
    "LIndiae": "Linde",
}

PLAYER_ALIAS_MAP = {
    "R. Gurbaz": "Rahmanullah Gurbaz",
    "D. Singh Airee": "Dipendra Singh Airee",
    "S. Rutherford": "Sherfane Rutherford",
    "T. Marumani": "Tadiwanashe Marumani",
    "T. Musekiwa": "Tashinga Musekiwa",
    "M. Theekshana": "Maheesh Theekshana",
    "M. Nadeem": "Mohammad Nadeem",
    "N. Dhaliwal": "Navneet Dhaliwal",
    "G. Meade": "Gian-Piero Meade",
    "Gian Meade": "Gian-Piero Meade",
    "C. Kalugamage": "Crishan Kalugamage",
    "J. Loftie-Eaton": "Jan Nicol Loftie-Eaton",
    "R. Trumpelmann": "Ruben Trumpelmann",
    "Salman Ali Agha": "Salman Agha",
    "Shaheen Afridi": "Shaheen Shah Afridi",
    "Gulshan Jha": "Gulsan Jha",
    "Jaskarandeep": "Jaskaran Singh",
    "Azmat Omarzai": "Azmatullah Omarzai",
    "Varun Chakaravarthy": "Varun Chakravarthy",
}

# Team-specific short bowler names found in the Dismissal column
BOWLER_TEAM_ALIASES = {
    ("Pakistan", "Nawaz"): "Mohammad Nawaz",
    ("Pakistan", "Afridi"): "Shaheen Shah Afridi",
    ("Pakistan", "Shaheen Afridi"): "Shaheen Shah Afridi",
    ("Pakistan", "Abrar"): "Abrar Ahmed",
    ("Pakistan", "Mirza"): "Salman Mirza",
    ("Pakistan", "Saim"): "Saim Ayub",
    ("Netherlands", "Meekeren"): "Paul van Meekeren",
    ("Netherlands", "van Meekeren"): "Paul van Meekeren",
    ("Netherlands", "v.d. Merwe"): "Roelof van der Merwe",
    ("Netherlands", "van der Merwe"): "Roelof van der Merwe",
    ("Netherlands", "de Leede"): "Bas de Leede",
    ("Netherlands", "van Beek"): "Logan van Beek",
    ("Netherlands", "Dutt"): "Aryan Dutt",
    ("Netherlands", "Klein"): "Kyle Klein",
    ("Netherlands", "Klaassen"): "Fred Klaassen",
    ("India", "Varun"): "Varun Chakravarthy",
    ("India", "Chakaravarthy"): "Varun Chakravarthy",
    ("India", "Varun Chakaravarthy"): "Varun Chakravarthy",
    ("India", "Patel"): "Axar Patel",
    ("India", "Pandya"): "Hardik Pandya",
    ("India", "Dube"): "Shivam Dube",
    ("India", "Bumrah"): "Jasprit Bumrah",
    ("Canada", "Patel"): "Ansh Patel",
    ("Canada", "Bin Zafar"): "Saad Bin Zafar",
    ("Canada", "D. Heyliger"): "Dilon Heyliger",
    ("Canada", "Heyliger"): "Dilon Heyliger",
    ("Canada", "Jaskarandeep"): "Jaskaran Singh",
    ("England", "Rashid"): "Adil Rashid",
    ("England", "Curran"): "Sam Curran",
    ("England", "Archer"): "Jofra Archer",
    ("England", "Overton"): "Jamie Overton",
    ("England", "Dawson"): "Liam Dawson",
    ("England", "Jacks"): "Will Jacks",
    ("Afghanistan", "Rashid"): "Rashid Khan",
    ("Afghanistan", "Omarzai"): "Azmatullah Omarzai",
    ("Afghanistan", "Mujeeb"): "Mujeeb Ur Rahman",
    ("Afghanistan", "M. Nabi"): "Mohammad Nabi",
    ("New Zealand", "Ferguson"): "Lockie Ferguson",
    ("New Zealand", "L. Ferguson"): "Lockie Ferguson",
    ("New Zealand", "R. Ravindra"): "Rachin Ravindra",
    ("New Zealand", "Ravindra"): "Rachin Ravindra",
    ("New Zealand", "G. Phillips"): "Glenn Phillips",
    ("New Zealand", "Phillips"): "Glenn Phillips",
    ("New Zealand", "Henry"): "Matt Henry",
    ("New Zealand", "Duffy"): "Jacob Duffy",
    ("New Zealand", "Santner"): "Mitchell Santner",
    ("New Zealand", "Neesham"): "James Neesham",
    ("New Zealand", "Jamieson"): "Kyle Jamieson",
    ("Sri Lanka", "Theekshana"): "Maheesh Theekshana",
    ("Sri Lanka", "Hasaranga"): "Wanindu Hasaranga",
    ("Sri Lanka", "Chameera"): "Dushmantha Chameera",
    ("Sri Lanka", "D. Chameera"): "Dushmantha Chameera",
    ("Sri Lanka", "Pathirana"): "Matheesha Pathirana",
    ("Sri Lanka", "Wellalage"): "Dunith Wellalage",
    ("Sri Lanka", "Hemantha"): "Dushan Hemantha",
    ("Sri Lanka", "Shanaka"): "Dasun Shanaka",
    ("Sri Lanka", "Madushanka"): "Dilshan Madushanka",
    ("Sri Lanka", "PHKD Mendis"): "Kamindu Mendis",
    ("Sri Lanka", "K. Mendis"): "Kamindu Mendis",
    ("South Africa", "Ngidi"): "Lungi Ngidi",
    ("South Africa", "Rabada"): "Kagiso Rabada",
    ("South Africa", "Jansen"): "Marco Jansen",
    ("South Africa", "Bosch"): "Corbin Bosch",
    ("South Africa", "Maharaj"): "Keshav Maharaj",
    ("South Africa", "Linde"): "George Linde",
    ("South Africa", "Markram"): "Aiden Markram",
    ("West Indies", "Holder"): "Jason Holder",
    ("West Indies", "Motie"): "Gudakesh Motie",
    ("West Indies", "Shepherd"): "Romario Shepherd",
    ("West Indies", "Joseph"): "Shamar Joseph",
    ("West Indies", "Hosein"): "Akeal Hosein",
    ("West Indies", "Forde"): "Matthew Forde",
    ("West Indies", "Chase"): "Roston Chase",
    ("Australia", "Zampa"): "Adam Zampa",
    ("Australia", "Ellis"): "Nathan Ellis",
    ("Australia", "Stoinis"): "Marcus Stoinis",
    ("Australia", "Green"): "Cameron Green",
    ("Australia", "Kuhnemann"): "Matthew Kuhnemann",
    ("Zimbabwe", "Muzarabani"): "Blessing Muzarabani",
    ("Zimbabwe", "Ngarava"): "Richard Ngarava",
    ("Zimbabwe", "Evans"): "Brad Evans",
    ("Zimbabwe", "Burl"): "Ryan Burl",
    ("Zimbabwe", "Cremer"): "Graeme Cremer",
    ("Zimbabwe", "Masakadza"): "Wellington Masakadza",
    ("Zimbabwe", "Maposa"): "Tinotenda Maposa",
    ("Ireland", "MR Adair"): "Mark Adair",
    ("Ireland", "Dockrell"): "George Dockrell",
    ("Ireland", "Delany"): "Gareth Delany",
    ("Ireland", "McCarthy"): "Barry McCarthy",
    ("Ireland", "Humphreys"): "Matthew Humphreys",
    ("Ireland", "Little"): "Josh Little",
    ("Ireland", "Tector"): "Harry Tector",
    ("Scotland", "Leask"): "Michael Leask",
    ("Scotland", "Watt"): "Mark Watt",
    ("Scotland", "Currie"): "Brad Currie",
    ("Scotland", "Davidson"): "Oliver Davidson",
    ("Scotland", "Sharif"): "Safyaan Sharif",
    ("Scotland", "Wheal"): "Brad Wheal",
    ("Scotland", "McMullen"): "Brandon McMullen",
    ("Italy", "BAD Manenti"): "Ben Manenti",
    ("Italy", "B. Manenti"): "Ben Manenti",
    ("Italy", "Manenti"): "Ben Manenti",
    ("Italy", "Smuts"): "JJ Smuts",
    ("Italy", "Stewart"): "Grant Stewart",
    ("Italy", "Kalugamage"): "Crishan Kalugamage",
    ("Italy", "Draca"): "Thomas Draca",
    ("Italy", "Jack Draca"): "Thomas Draca",
    ("Italy", "Hasan"): "Ali Hasan",
    ("UAE", "Junaid"): "Junaid Siddique",
    ("UAE", "Arfan"): "Muhammad Arfan",
    ("UAE", "Jawadullah"): "Muhammad Jawadullah",
    ("UAE", "Farooq"): "Muhammad Farooq",
    ("USA", "van Schalkwyk"): "Shadley van Schalkwyk",
    ("USA", "Netravalkar"): "Saurabh Netravalkar",
    ("USA", "Kenjige"): "Nosthush Kenjige",
    ("USA", "Ranjane"): "Shubham Ranjane",
    ("Namibia", "Erasmus"): "Gerhard Erasmus",
    ("Namibia", "Smit"): "JJ Smit",
    ("Namibia", "Scholtz"): "Bernard Scholtz",
    ("Namibia", "Shikongo"): "Ben Shikongo",
    ("Namibia", "Myburgh"): "Willem Myburgh",
    ("Oman", "Ramanandi"): "Jiten Ramanandi",
    ("Nepal", "Yadav"): "Nandan Yadav",
}


def clean_player_name(name: str) -> str:
    """Clean captain/keeper markers, fix CSV typos, and standardize names."""
    if pd.isna(name):
        return ""
    cleaned = str(name).strip()
    cleaned = re.sub(r"\(c\)|†", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for bad, good in PLAYER_NAME_FIXES.items():
        cleaned = cleaned.replace(bad, good)
    return PLAYER_ALIAS_MAP.get(cleaned, cleaned)


def clean_team_name(name: str) -> str:
    """Strip whitespace and fix known team spelling typos."""
    if pd.isna(name):
        return ""
    cleaned = str(name).strip()
    return TEAM_NAME_MAP.get(cleaned, cleaned)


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
    """Load teams_clean.csv and return a cleaned, analysis-ready DataFrame."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")

    # Trim column names and string columns
    df.columns = [c.strip() for c in df.columns]
    for col in ["Date", "Team", "Vs", "Player", "Dismissal"]:
        df[col] = df[col].astype(str).str.strip()

    # Standardize team and player names
    df["Team"] = df["Team"].apply(clean_team_name)
    df["Vs"] = df["Vs"].apply(clean_team_name)
    df["Player"] = df["Player"].apply(clean_player_name)

    # Convert numeric columns safely (handles '-' and '#DIV/0!')
    int_cols = ["R", "B", "4s", "6s", "Chase", "Win"]
    float_cols = ["M", "SR", "BoundaryRate", "RunMint"]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse dates and build a unique Match_ID (Date + sorted pair of teams)
    df["Parsed_Date"] = pd.to_datetime(df["Date"], format="%d.%m.%y", errors="coerce")
    df["Match_Date"] = df["Parsed_Date"].dt.strftime("%Y-%m-%d").fillna(df["Date"])
    df["Match_ID"] = df.apply(
        lambda r: f"{r['Match_Date']} | {' vs '.join(sorted([r['Team'], r['Vs']]))}",
        axis=1,
    )

    # Derived batting metrics
    df["Boundary_Runs"] = df["4s"] * 4 + df["6s"] * 6
    df["Is_Out"] = ~df["Dismissal"].str.lower().str.startswith(
        ("not out", "retired hurt")
    )

    return df


def extract_bowling_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract wickets per bowler from the Dismissal column.

    NOTE: teams_clean.csv is a batting scorecard dataset and does not contain
    individual bowler overs bowled or runs conceded. Therefore, we compute an
    Estimated Economy Rate proxy using the opposing team's innings run rate
    in matches where the bowler took wickets.
    """
    # Compute innings run rate for each team innings: Runs / (Balls / 6)
    innings_rr = (
        df.groupby(["Match_ID", "Team"], as_index=False)
        .agg(Innings_Runs=("R", "sum"), Innings_Balls=("B", "sum"))
    )
    innings_rr["Innings_RR"] = np.where(
        innings_rr["Innings_Balls"] > 0,
        innings_rr["Innings_Runs"] / (innings_rr["Innings_Balls"] / 6.0),
        np.nan,
    )

    # Map known players by team for surname fallback matching
    team_players = df.groupby("Team")["Player"].unique().to_dict()
    all_players = df["Player"].unique().tolist()

    # Global fallback alias map (handles occasional mismatched team rows in raw CSV)
    global_bowler_aliases = {short: full for (_, short), full in BOWLER_TEAM_ALIASES.items()}

    def resolve_bowler(raw_bowler: str, bowling_team: str) -> str:
        name = raw_bowler.strip()
        for bad, good in PLAYER_NAME_FIXES.items():
            name = name.replace(bad, good)
        name = re.sub(r"\s+", " ", name).strip()

        # 1. Exact team-specific alias lookup
        if (bowling_team, name) in BOWLER_TEAM_ALIASES:
            return BOWLER_TEAM_ALIASES[(bowling_team, name)]

        # 2. Exact match within the bowling team's roster
        roster = team_players.get(bowling_team, [])
        for p in roster:
            if p.lower() == name.lower():
                return p

        # 3. Unique surname match within the bowling team's roster
        surname_matches = [
            p for p in roster if p.lower().endswith(" " + name.lower()) or p.lower() == name.lower()
        ]
        if len(surname_matches) == 1:
            return surname_matches[0]

        # 4. Global alias or exact match fallback
        if name in global_bowler_aliases:
            return global_bowler_aliases[name]
        for p in all_players:
            if p.lower() == name.lower():
                return p

        return name

    records = []
    merged = df.merge(
        innings_rr[["Match_ID", "Team", "Innings_RR"]],
        on=["Match_ID", "Team"],
        how="left",
    )

    for _, row in merged.iterrows():
        dismissal = str(row["Dismissal"]).strip()
        lower = dismissal.lower()
        # Exclude non-bowler dismissals
        if lower.startswith(("not out", "run out", "retired")):
            continue

        match = re.search(r"(?:^|\s)b\s+(.+)$", dismissal, flags=re.IGNORECASE)
        if match:
            raw_bowler = match.group(1).strip()
            bowling_team = row["Vs"]
            bowler_name = resolve_bowler(raw_bowler, bowling_team)
            records.append(
                {
                    "Match_ID": row["Match_ID"],
                    "Match_Date": row["Match_Date"],
                    "Bowler": bowler_name,
                    "Bowling_Team": bowling_team,
                    "Opponent": row["Team"],
                    "Team_Win": 1 - int(row["Win"]),
                    "Innings_RR_Proxy": row["Innings_RR"],
                }
            )

    return pd.DataFrame(records)


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Question 1: Top 10 Batsmen by Total Runs
# ---------------------------------------------------------------------------
def q1_top_10_batsmen(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q1. Top 10 Batsmen Based on Total Runs Scored Across All Matches")
    res = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Innings=("R", "count"),
            Total_Runs=("R", "sum"),
            Balls_Faced=("B", "sum"),
            Fours=("4s", "sum"),
            Sixes=("6s", "sum"),
        )
    )
    res["Strike_Rate"] = np.where(
        res["Balls_Faced"] > 0, (res["Total_Runs"] / res["Balls_Faced"]) * 100, 0.0
    ).round(2)
    top10 = res.sort_values(by=["Total_Runs", "Strike_Rate"], ascending=[False, False]).head(10)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 2: Top 10 Players by Strike Rate (Minimum 50 Balls Faced)
# ---------------------------------------------------------------------------
def q2_highest_strike_rate_min_50_balls(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q2. Top 10 Players with Highest Strike Rate (Min. 50 Balls Faced)")
    res = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Innings=("R", "count"),
            Total_Runs=("R", "sum"),
            Balls_Faced=("B", "sum"),
        )
    )
    eligible = res[res["Balls_Faced"] >= 50].copy()
    eligible["Strike_Rate"] = ((eligible["Total_Runs"] / eligible["Balls_Faced"]) * 100).round(2)
    top10 = eligible.sort_values(by=["Strike_Rate", "Total_Runs"], ascending=[False, False]).head(10)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 3: Most Fours (4s) and Most Sixes (6s)
# ---------------------------------------------------------------------------
def q3_most_fours_and_sixes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("Q3. Players with Most Fours (4s) and Most Sixes (6s)")
    boundaries = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Total_Runs=("R", "sum"),
            Total_4s=("4s", "sum"),
            Total_6s=("6s", "sum"),
        )
    )

    max_4s = boundaries["Total_4s"].max()
    most_4s = boundaries[boundaries["Total_4s"] == max_4s]

    max_6s = boundaries["Total_6s"].max()
    most_6s = boundaries[boundaries["Total_6s"] == max_6s]

    print(f"Most Fours (4s) — {max_4s}:")
    print(most_4s[["Player", "Team", "Total_4s", "Total_Runs"]].to_string(index=False))

    print(f"\nMost Sixes (6s) — {max_6s}:")
    print(most_6s[["Player", "Team", "Total_6s", "Total_Runs"]].to_string(index=False))

    print("\nTop 5 in Fours:")
    print(
        boundaries.sort_values(by=["Total_4s", "Total_Runs"], ascending=False)
        .head(5)[["Player", "Team", "Total_4s", "Total_Runs"]]
        .to_string(index=False)
    )
    print("\nTop 5 in Sixes:")
    print(
        boundaries.sort_values(by=["Total_6s", "Total_Runs"], ascending=False)
        .head(5)[["Player", "Team", "Total_6s", "Total_Runs"]]
        .to_string(index=False)
    )
    return most_4s, most_6s


# ---------------------------------------------------------------------------
# Question 4: Team with Highest Number of Match Wins
# ---------------------------------------------------------------------------
def q4_team_most_wins(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q4. Team with Highest Number of Match Wins")
    # Deduplicate to one row per team per match before counting wins
    team_matches = (
        df.groupby(["Match_ID", "Team"], as_index=False)
        .agg(Win=("Win", "max"))
    )
    team_wins = (
        team_matches.groupby("Team", as_index=False)
        .agg(Matches_Played=("Match_ID", "count"), Wins=("Win", "sum"))
    )
    team_wins["Losses"] = team_wins["Matches_Played"] - team_wins["Wins"]
    team_wins["Win_Rate_%"] = (
        (team_wins["Wins"] / team_wins["Matches_Played"]) * 100
    ).round(2)
    team_wins = team_wins.sort_values(
        by=["Wins", "Win_Rate_%"], ascending=[False, False]
    )

    max_wins = team_wins["Wins"].max()
    top_teams = team_wins[team_wins["Wins"] == max_wins]
    winners_str = ", ".join(top_teams["Team"].tolist())
    print(f"Top Team(s): {winners_str} with {max_wins} win(s)\n")
    print(team_wins.to_string(index=False))
    return team_wins


# ---------------------------------------------------------------------------
# Question 5: Highest Run Scorer in Each Match
# ---------------------------------------------------------------------------
def q5_highest_scorer_per_match(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q5. Highest Run Scorer for Each Match")
    max_runs_per_match = df.groupby("Match_ID")["R"].transform("max")
    top_scorers = (
        df[df["R"] == max_runs_per_match][
            ["Parsed_Date", "Match_Date", "Player", "Team", "Vs", "R", "B", "4s", "6s"]
        ]
        .rename(columns={"Vs": "Opponent", "R": "Runs_Scored", "B": "Balls"})
        .sort_values(by=["Parsed_Date", "Team", "Runs_Scored"], ascending=[True, True, False])
        .drop(columns=["Parsed_Date"])
    )
    print(top_scorers.to_string(index=False))
    return top_scorers


# ---------------------------------------------------------------------------
# Question 6: Chasing vs Batting First Comparison
# ---------------------------------------------------------------------------
def q6_chasing_vs_batting_first(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q6. Team Performance Comparison: Batting First vs Chasing")
    team_innings = (
        df.groupby(["Match_ID", "Team", "Vs", "Chase", "Win"], as_index=False)
        .agg(
            Team_Runs=("R", "sum"),
            Team_Balls=("B", "sum"),
            Team_4s=("4s", "sum"),
            Team_6s=("6s", "sum"),
            Wickets_Lost=("Is_Out", "sum"),
        )
    )
    team_innings["Run_Rate"] = np.where(
        team_innings["Team_Balls"] > 0,
        team_innings["Team_Runs"] / (team_innings["Team_Balls"] / 6.0),
        0.0,
    )
    team_innings["Situation"] = team_innings["Chase"].map(
        {0: "Batting First", 1: "Chasing"}
    )

    summary = (
        team_innings.groupby("Situation", as_index=False)
        .agg(
            Total_Innings=("Match_ID", "count"),
            Wins=("Win", "sum"),
            Win_Rate_Pct=("Win", lambda s: round(s.mean() * 100, 2)),
            Avg_Runs=("Team_Runs", lambda s: round(s.mean(), 2)),
            Median_Runs=("Team_Runs", lambda s: round(s.median(), 2)),
            Max_Runs=("Team_Runs", "max"),
            Avg_Run_Rate=("Run_Rate", lambda s: round(s.mean(), 2)),
            Avg_4s=("Team_4s", lambda s: round(s.mean(), 2)),
            Avg_6s=("Team_6s", lambda s: round(s.mean(), 2)),
            Avg_Wickets_Lost=("Wickets_Lost", lambda s: round(s.mean(), 2)),
        )
    )
    print(summary.to_string(index=False))

    # Print concise comparison takeaway
    bf = summary[summary["Situation"] == "Batting First"].iloc[0]
    ch = summary[summary["Situation"] == "Chasing"].iloc[0]
    better_win = "Batting First" if bf["Win_Rate_Pct"] > ch["Win_Rate_Pct"] else (
        "Chasing" if ch["Win_Rate_Pct"] > bf["Win_Rate_Pct"] else "Equal in both situations"
    )
    print(
        f"\nInsight: Teams win more often when '{better_win}' "
        f"(Batting First Win Rate: {bf['Win_Rate_Pct']}% vs Chasing Win Rate: {ch['Win_Rate_Pct']}%). "
        f"Average team batter-runs are {bf['Avg_Runs']} batting first vs {ch['Avg_Runs']} chasing."
    )
    return summary


# ---------------------------------------------------------------------------
# Question 7: Top 10 Bowlers by Wickets & Economy Rates
# ---------------------------------------------------------------------------
def q7_top_10_bowlers(bowling_df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q7. Top 10 Bowlers Based on Total Wickets Taken & Economy Rate")
    print(
        "Note: teams_clean.csv is a batting scorecard dataset without individual\n"
        "      overs bowled or runs conceded. Wickets are extracted from the\n"
        "      Dismissal column, and Est_Economy_Rate is the average opponent\n"
        "      innings run rate in matches where the bowler took wickets.\n"
    )
    bowlers = (
        bowling_df.groupby("Bowler", as_index=False)
        .agg(
            Team=("Bowling_Team", lambda s: s.mode().iat[0]),
            Total_Wickets=("Match_ID", "count"),
            Matches_With_Wickets=("Match_ID", "nunique"),
            Est_Economy_Rate=("Innings_RR_Proxy", lambda s: round(s.mean(), 2)),
        )
        .sort_values(
            by=["Total_Wickets", "Est_Economy_Rate"], ascending=[False, True]
        )
    )
    top10 = bowlers.head(10)
    print(top10.to_string(index=False))
    return top10


# ---------------------------------------------------------------------------
# Question 8: Most Boundary Runs & Strike Rate Comparison vs Other Players
# ---------------------------------------------------------------------------
def q8_boundary_runs_and_sr_comparison(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q8. Top Boundary Run Scorers & Strike Rate Comparison vs Other Players")
    players = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Total_Runs=("R", "sum"),
            Balls_Faced=("B", "sum"),
            Fours=("4s", "sum"),
            Sixes=("6s", "sum"),
            Boundary_Runs=("Boundary_Runs", "sum"),
        )
    )
    players = players[players["Balls_Faced"] > 0].copy()
    players["Strike_Rate"] = ((players["Total_Runs"] / players["Balls_Faced"]) * 100).round(2)
    players["Boundary_Pct_of_Runs"] = np.where(
        players["Total_Runs"] > 0,
        ((players["Boundary_Runs"] / players["Total_Runs"]) * 100).round(2),
        0.0,
    )

    players = players.sort_values(by=["Boundary_Runs", "Strike_Rate"], ascending=[False, False])
    top10 = players.head(10)
    others = players.iloc[10:]

    print("Top 10 Players by Boundary Runs (4s * 4 + 6s * 6):")
    print(top10.to_string(index=False))

    # Weighted and mean strike rate comparison
    top10_weighted_sr = (top10["Total_Runs"].sum() / top10["Balls_Faced"].sum()) * 100
    others_weighted_sr = (others["Total_Runs"].sum() / others["Balls_Faced"].sum()) * 100
    top10_mean_sr = top10["Strike_Rate"].mean()
    others_mean_sr = others["Strike_Rate"].mean()
    corr = players["Boundary_Pct_of_Runs"].corr(players["Strike_Rate"])

    comparison = pd.DataFrame(
        [
            {
                "Group": "Top 10 Boundary Scorers",
                "Players": len(top10),
                "Avg_Boundary_Runs": round(top10["Boundary_Runs"].mean(), 2),
                "Weighted_Strike_Rate": round(top10_weighted_sr, 2),
                "Mean_Player_SR": round(top10_mean_sr, 2),
            },
            {
                "Group": "All Other Players",
                "Players": len(others),
                "Avg_Boundary_Runs": round(others["Boundary_Runs"].mean(), 2),
                "Weighted_Strike_Rate": round(others_weighted_sr, 2),
                "Mean_Player_SR": round(others_mean_sr, 2),
            },
        ]
    )
    print("\nStrike Rate Comparison:")
    print(comparison.to_string(index=False))
    print(
        f"\nCorrelation between Boundary % of Runs and Strike Rate: {corr:.3f} "
        f"(Top 10 boundary hitters strike {top10_weighted_sr - others_weighted_sr:+.2f} "
        f"SR points higher than all other players)."
    )
    return top10


# ---------------------------------------------------------------------------
# Question 9: Custom Player Performance Score -> Top 20 Batsmen
# ---------------------------------------------------------------------------
def q9_player_performance_score_top20(df: pd.DataFrame) -> pd.DataFrame:
    print_section("Q9. Top 20 Batsmen Ranked by Custom Player Performance Score")
    print(
        "Formula (Min-Max Normalized 0-100):\n"
        "  Performance Score = 0.35*Norm(Runs) + 0.25*Norm(Strike Rate)\n"
        "                    + 0.15*Norm(4s)   + 0.15*Norm(6s) + 0.10*Norm(Balls Faced)\n"
    )
    batsmen = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Innings=("R", "count"),
            Runs=("R", "sum"),
            Balls_Faced=("B", "sum"),
            Fours=("4s", "sum"),
            Sixes=("6s", "sum"),
        )
    )
    batsmen = batsmen[batsmen["Balls_Faced"] > 0].copy()
    batsmen["Strike_Rate"] = ((batsmen["Runs"] / batsmen["Balls_Faced"]) * 100).round(2)

    # Cap extreme 1-ball SR outliers (e.g. 600 SR off 1 ball) by weighting SR with confidence
    batsmen["Effective_SR"] = batsmen["Strike_Rate"] * np.minimum(batsmen["Balls_Faced"] / 20.0, 1.0)

    batsmen["Performance_Score"] = (
        0.35 * min_max_scale(batsmen["Runs"])
        + 0.25 * min_max_scale(batsmen["Effective_SR"])
        + 0.15 * min_max_scale(batsmen["Fours"])
        + 0.15 * min_max_scale(batsmen["Sixes"])
        + 0.10 * min_max_scale(batsmen["Balls_Faced"])
    ).round(2)

    top20 = (
        batsmen.sort_values(by="Performance_Score", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    top20.insert(0, "Rank", top20.index + 1)
    display_cols = [
        "Rank",
        "Player",
        "Team",
        "Innings",
        "Runs",
        "Balls_Faced",
        "Strike_Rate",
        "Fours",
        "Sixes",
        "Performance_Score",
    ]
    print(top20[display_cols].to_string(index=False))
    return top20[display_cols]


# ---------------------------------------------------------------------------
# Question 10: Combined Batting & Bowling -> Top 10 All-Rounders (Match Impact Score)
# ---------------------------------------------------------------------------
def q10_top_10_all_rounders_impact_score(
    df: pd.DataFrame, bowling_df: pd.DataFrame
) -> pd.DataFrame:
    print_section("Q10. Top 10 All-Round Performers Ranked by Custom Match Impact Score")
    print(
        "Formula (All-Rounders with Runs > 0 & Wickets > 0, Min-Max Normalized 0-100):\n"
        "  Match Impact Score = 0.25*Norm(Runs) + 0.25*Norm(Wickets)\n"
        "                     + 0.15*Norm(Strike Rate) + 0.10*InvNorm(Est_Economy_Rate)\n"
        "                     + 0.15*Norm(Boundary Runs) + 0.10*Norm(Win Rate %)\n"
    )
    batting_stats = (
        df.groupby("Player", as_index=False)
        .agg(
            Team=("Team", lambda s: s.mode().iat[0]),
            Matches_Batted=("Match_ID", "nunique"),
            Runs=("R", "sum"),
            Balls_Faced=("B", "sum"),
            Fours=("4s", "sum"),
            Sixes=("6s", "sum"),
            Boundary_Runs=("Boundary_Runs", "sum"),
            Bat_Wins=("Win", "sum"),
        )
    )
    batting_stats["Strike_Rate"] = np.where(
        batting_stats["Balls_Faced"] > 0,
        (batting_stats["Runs"] / batting_stats["Balls_Faced"]) * 100,
        0.0,
    ).round(2)

    bowling_stats = (
        bowling_df.groupby("Bowler", as_index=False)
        .agg(
            Bowling_Team=("Bowling_Team", lambda s: s.mode().iat[0]),
            Wickets=("Match_ID", "count"),
            Est_Economy_Rate=("Innings_RR_Proxy", "mean"),
        )
        .rename(columns={"Bowler": "Player"})
    )
    bowling_stats["Est_Economy_Rate"] = bowling_stats["Est_Economy_Rate"].round(2)

    # Combine batting & bowling datasets
    combined = pd.merge(batting_stats, bowling_stats, on="Player", how="inner")

    # Filter for true all-rounders (contributed both with bat and ball)
    all_rounders = combined[(combined["Runs"] > 0) & (combined["Wickets"] > 0)].copy()

    # Calculate match win rate across all matches played by the player
    bat_matches = df[["Player", "Match_ID", "Win"]].drop_duplicates()
    bowl_matches = (
        bowling_df[["Bowler", "Match_ID", "Team_Win"]]
        .rename(columns={"Bowler": "Player", "Team_Win": "Win"})
        .drop_duplicates()
    )
    all_player_matches = pd.concat([bat_matches, bowl_matches], ignore_index=True).drop_duplicates(
        subset=["Player", "Match_ID"]
    )
    win_summary = (
        all_player_matches.groupby("Player", as_index=False)
        .agg(Total_Matches=("Match_ID", "count"), Matches_Won=("Win", "sum"))
    )
    win_summary["Win_Rate_%"] = (
        (win_summary["Matches_Won"] / win_summary["Total_Matches"]) * 100
    ).round(2)

    all_rounders = all_rounders.merge(win_summary, on="Player", how="left")

    # Compute Match Impact Score using all 6 required factors
    all_rounders["Match_Impact_Score"] = (
        0.25 * min_max_scale(all_rounders["Runs"])
        + 0.25 * min_max_scale(all_rounders["Wickets"])
        + 0.15 * min_max_scale(all_rounders["Strike_Rate"])
        + 0.10 * min_max_scale(all_rounders["Est_Economy_Rate"], invert=True)
        + 0.15 * min_max_scale(all_rounders["Boundary_Runs"])
        + 0.10 * min_max_scale(all_rounders["Win_Rate_%"])
    ).round(2)

    top10 = (
        all_rounders.sort_values(by="Match_Impact_Score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top10.insert(0, "Rank", top10.index + 1)
    display_cols = [
        "Rank",
        "Player",
        "Team",
        "Runs",
        "Strike_Rate",
        "Boundary_Runs",
        "Wickets",
        "Est_Economy_Rate",
        "Matches_Won",
        "Win_Rate_%",
        "Match_Impact_Score",
    ]
    print(top10[display_cols].to_string(index=False))
    return top10[display_cols]


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    bowling_df = extract_bowling_data(df)

    print(
        f"Loaded {len(df)} batting records across {df['Match_ID'].nunique()} matches "
        f"and {df['Team'].nunique()} teams."
    )
    print(f"Extracted {len(bowling_df)} bowler wickets from Dismissal records.")

    q1_top_10_batsmen(df)
    q2_highest_strike_rate_min_50_balls(df)
    q3_most_fours_and_sixes(df)
    q4_team_most_wins(df)
    q5_highest_scorer_per_match(df)
    q6_chasing_vs_batting_first(df)
    q7_top_10_bowlers(bowling_df)
    q8_boundary_runs_and_sr_comparison(df)
    q9_player_performance_score_top20(df)
    q10_top_10_all_rounders_impact_score(df, bowling_df)


if __name__ == "__main__":
    main()
