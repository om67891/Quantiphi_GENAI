"""
data_processor.py
-----------------
Loads the Employee_Data CSV and provides typed data summaries
that are passed to Gemini as context.  Every public function returns
a dict that is safe to JSON-serialise and to embed in an LLM prompt.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from functools import lru_cache
from typing import Any

# ──────────────────────────────────────────────
# Load & cache the dataframe
# ──────────────────────────────────────────────

DATA_PATH = Path(os.getenv("DATA_FILE_PATH", "./data/Employee_Data.csv"))


@lru_cache(maxsize=1)
def _load_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    # Drop fully-empty trailing columns (artefact from Excel export)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = df.columns.str.strip()
    # Numeric coercion for key columns
    numeric_cols = [
        "Performance_Rating", "Technical_Skills_Rating",
        "Communication_Skills_Rating", "Problem_Solving_Skills_Rating",
        "Leadership_Qualities_Rating", "Teamwork_Skills_Rating",
        "Initiative_Rating", "Adaptability_Rating", "Creativity_Rating",
        "Employee_Engagement_Score", "Professional_Development_Hours",
        "Annual_Salary_Increase_Percentage", "Performance_Bonus_Percentage",
        "Mentor_Rating", "Work_Hours_Per_Week", "Overtime_Hours_Per_Week",
        "Recruitment_Cost", "Time_to_Hire",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_df() -> pd.DataFrame:
    return _load_df()


# ──────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────

def _safe(val: Any) -> Any:
    """Convert numpy types to native Python for JSON serialisation."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return round(float(val), 4)
    if isinstance(val, float) and np.isnan(val):
        return None
    return val


def _series_summary(s: pd.Series) -> dict:
    desc = s.describe()
    return {k: _safe(v) for k, v in desc.to_dict().items()}


def _top_n(df: pd.DataFrame, col: str, n: int = 10) -> list[dict]:
    return df.nlargest(n, col)[
        ["Employee_ID", "Department", "Job_Title", col]
    ].to_dict(orient="records")


# ══════════════════════════════════════════════
# Section 1 – Performance & Skill Analytics
# ══════════════════════════════════════════════

def section1_skills_performance() -> dict:
    df = get_df()
    skill_cols = [
        "Technical_Skills_Rating", "Communication_Skills_Rating",
        "Problem_Solving_Skills_Rating", "Performance_Rating"
    ]
    corr = df[skill_cols].corr()["Performance_Rating"].drop("Performance_Rating")
    high_perf = df[df["Performance_Rating"] >= 10]
    low_perf  = df[df["Performance_Rating"] <= 5]

    high_low_sample = {
        "high_performers": high_perf[skill_cols].describe().to_dict(),
        "low_performers":  low_perf[skill_cols].describe().to_dict(),
    }

    # Top 10 % ideal profile
    threshold = df["Performance_Rating"].quantile(0.9)
    top_10 = df[df["Performance_Rating"] >= threshold]
    rating_cols = [c for c in df.columns if "_Rating" in c]
    ideal_profile = {c: _safe(top_10[c].mean()) for c in rating_cols if c in top_10.columns}

    return {
        "skill_performance_correlation": {k: _safe(v) for k, v in corr.to_dict().items()},
        "high_vs_low_performer_stats":   high_low_sample,
        "ideal_employee_profile":        ideal_profile,
        "high_perf_count":               int(len(high_perf)),
        "low_perf_count":                int(len(low_perf)),
        "total_employees":               int(len(df)),
    }


# ══════════════════════════════════════════════
# Section 2 – Training, Mentorship & Development
# ══════════════════════════════════════════════

def section2_training_mentorship() -> dict:
    df = get_df()
    corr_dev_perf = _safe(df[["Professional_Development_Hours", "Performance_Rating"]].corr()
                          .loc["Professional_Development_Hours", "Performance_Rating"])
    corr_dev_promo = _safe(df[["Professional_Development_Hours", "Number_Of_Promotions"]].corr()
                           .loc["Professional_Development_Hours", "Number_Of_Promotions"]) \
        if "Number_Of_Promotions" in df.columns else None

    training_effect = df.groupby("Training_Program")["Performance_Rating"] \
        .agg(["mean", "median", "count"]).reset_index().to_dict(orient="records")

    mentor_effect = {}
    if "Mentor_Rating" in df.columns:
        corr_mentor = df[["Mentor_Rating", "Performance_Rating"]].corr() \
            .loc["Mentor_Rating", "Performance_Rating"]
        mentor_effect["mentor_rating_vs_performance_corr"] = _safe(corr_mentor)

    if "Internship_Conversion_Status" in df.columns and "Mentor_Rating" in df.columns:
        conv = df.groupby("Internship_Conversion_Status")["Mentor_Rating"].mean()
        mentor_effect["avg_mentor_rating_by_conversion"] = {k: _safe(v) for k, v in conv.to_dict().items()}

    return {
        "dev_hours_vs_performance_corr": corr_dev_perf,
        "dev_hours_vs_promotions_corr":  corr_dev_promo,
        "training_program_effect":       training_effect,
        "mentor_effect":                 mentor_effect,
    }


# ══════════════════════════════════════════════
# Section 3 – Behavioral & Soft Skills
# ══════════════════════════════════════════════

def section3_soft_skills() -> dict:
    df = get_df()
    soft_cols = [
        "Leadership_Qualities_Rating", "Teamwork_Skills_Rating",
        "Adaptability_Rating", "Creativity_Rating",
        "Initiative_Rating", "Employee_Engagement_Score"
    ]
    soft_cols = [c for c in soft_cols if c in df.columns]

    stats = {c: _series_summary(df[c].dropna()) for c in soft_cols}

    engagement_corrs = {}
    for col in ["Employee_Job_Satisfaction_Score", "Employee_Resignation_Status"]:
        if col in df.columns:
            if df[col].dtype == object:
                df[col + "_binary"] = (df[col] == "Yes").astype(int)
                engagement_corrs[col] = _safe(
                    df[["Employee_Engagement_Score", col + "_binary"]].corr()
                    .loc["Employee_Engagement_Score", col + "_binary"]
                )
            else:
                engagement_corrs[col] = _safe(
                    df[["Employee_Engagement_Score", col]].corr()
                    .loc["Employee_Engagement_Score", col]
                )

    high_conflict = df[df["Conflict_Resolution_Cases"] > df["Conflict_Resolution_Cases"].quantile(0.75)] \
        if "Conflict_Resolution_Cases" in df.columns else pd.DataFrame()
    conflict_teamwork = None
    if not high_conflict.empty and "Teamwork_Skills_Rating" in df.columns:
        conflict_teamwork = _safe(high_conflict["Teamwork_Skills_Rating"].mean())

    return {
        "soft_skill_stats":              stats,
        "engagement_correlations":       engagement_corrs,
        "high_conflict_avg_teamwork":    conflict_teamwork,
    }


# ══════════════════════════════════════════════
# Section 4 – Project & Work Performance
# ══════════════════════════════════════════════

def section4_project_analysis() -> dict:
    df = get_df()
    outcome_col = "Project_Outcome"
    if outcome_col not in df.columns:
        return {"error": "Project_Outcome column not found"}

    by_complexity = df.groupby(["Project_Complexity", outcome_col]).size() \
        .reset_index(name="count").to_dict(orient="records") \
        if "Project_Complexity" in df.columns else []

    by_size = df.groupby(["Project_Size", outcome_col]).size() \
        .reset_index(name="count").to_dict(orient="records") \
        if "Project_Size" in df.columns else []

    role_perf = df.groupby("Project_Role")["Performance_Rating"] \
        .agg(["mean", "count"]).reset_index().to_dict(orient="records") \
        if "Project_Role" in df.columns else []

    skill_cols = [
        "Technical_Skills_Rating", "Communication_Skills_Rating",
        "Problem_Solving_Skills_Rating", "Leadership_Qualities_Rating",
        "Teamwork_Skills_Rating"
    ]
    outcome_skill = {}
    for outcome in df[outcome_col].dropna().unique():
        sub = df[df[outcome_col] == outcome]
        outcome_skill[outcome] = {c: _safe(sub[c].mean()) for c in skill_cols if c in sub.columns}

    return {
        "outcome_by_complexity": by_complexity,
        "outcome_by_size":       by_size,
        "performance_by_role":   role_perf,
        "skill_means_by_outcome": outcome_skill,
    }


# ══════════════════════════════════════════════
# Section 5 – Attrition & Retention
# ══════════════════════════════════════════════

def section5_attrition() -> dict:
    df = get_df()
    res_col = "Employee_Resignation_Status"
    if res_col not in df.columns:
        return {"error": "Employee_Resignation_Status not found"}

    resign = df[df[res_col] == "Yes"]
    retain = df[df[res_col] == "No"]

    compare_cols = [
        "Employee_Work_Life_Balance_Rating", "Overtime_Hours_Per_Week",
        "Employee_Engagement_Score", "Performance_Rating",
        "Annual_Salary_Increase_Percentage", "Performance_Bonus_Percentage"
    ]
    compare = {}
    for c in compare_cols:
        if c in df.columns:
            compare[c] = {
                "resigned": _safe(resign[c].mean()),
                "retained": _safe(retain[c].mean()),
            }

    attrition_rate = _safe(len(resign) / len(df) * 100)

    dept_attrition = df.groupby("Department")[res_col] \
        .apply(lambda x: round((x == "Yes").mean() * 100, 2)) \
        .reset_index(name="attrition_rate_pct").to_dict(orient="records") \
        if "Department" in df.columns else []

    return {
        "overall_attrition_rate_pct": attrition_rate,
        "resigned_vs_retained_comparison": compare,
        "attrition_by_department": dept_attrition,
        "resigned_count": int(len(resign)),
        "retained_count": int(len(retain)),
    }


# ══════════════════════════════════════════════
# Section 6 – Compensation & Benefits
# ══════════════════════════════════════════════

def section6_compensation() -> dict:
    df = get_df()
    comp_cols = [
        "Annual_Salary_Increase_Percentage", "Performance_Bonus_Percentage",
        "Performance_Rating"
    ]
    comp_cols = [c for c in comp_cols if c in df.columns]
    corr = df[comp_cols].corr().to_dict()
    corr_safe = {k: {k2: _safe(v2) for k2, v2 in v.items()} for k, v in corr.items()}

    # Underpaid = high performance, low salary increase
    if all(c in df.columns for c in ["Performance_Rating", "Annual_Salary_Increase_Percentage"]):
        perf_thresh   = df["Performance_Rating"].quantile(0.75)
        salary_thresh = df["Annual_Salary_Increase_Percentage"].quantile(0.25)
        underpaid = df[
            (df["Performance_Rating"] >= perf_thresh) &
            (df["Annual_Salary_Increase_Percentage"] <= salary_thresh)
        ]
        underpaid_count = int(len(underpaid))
    else:
        underpaid_count = None

    benefit_retention = {}
    for col in ["Employee_Stock_Options", "Employee_Health_Insurance_Coverage"]:
        if col in df.columns and "Employee_Resignation_Status" in df.columns:
            grp = df.groupby(col)["Employee_Resignation_Status"] \
                .apply(lambda x: round((x == "Yes").mean() * 100, 2))
            benefit_retention[col] = {k: _safe(v) for k, v in grp.to_dict().items()}

    return {
        "compensation_correlations": corr_safe,
        "potentially_underpaid_count": underpaid_count,
        "benefit_vs_resignation_rate": benefit_retention,
    }


# ══════════════════════════════════════════════
# Section 7 – Recruitment & Hiring
# ══════════════════════════════════════════════

def section7_recruitment() -> dict:
    df = get_df()
    source_perf = df.groupby("Hiring_Source")["Performance_Rating"] \
        .agg(["mean", "count"]).reset_index().to_dict(orient="records") \
        if "Hiring_Source" in df.columns else []

    if "Employee_Resignation_Status" in df.columns and "Hiring_Source" in df.columns:
        source_retention = df.groupby("Hiring_Source")["Employee_Resignation_Status"] \
            .apply(lambda x: round((x == "Yes").mean() * 100, 2)) \
            .reset_index(name="attrition_rate_pct").to_dict(orient="records")
    else:
        source_retention = []

    cost_perf = None
    if all(c in df.columns for c in ["Recruitment_Cost", "Performance_Rating"]):
        cost_perf = _safe(df[["Recruitment_Cost", "Performance_Rating"]].corr()
                          .loc["Recruitment_Cost", "Performance_Rating"])

    time_hire_perf = None
    if all(c in df.columns for c in ["Time_to_Hire", "Performance_Rating"]):
        time_hire_perf = _safe(df[["Time_to_Hire", "Performance_Rating"]].corr()
                               .loc["Time_to_Hire", "Performance_Rating"])

    return {
        "performance_by_hiring_source": source_perf,
        "attrition_by_hiring_source":   source_retention,
        "recruitment_cost_vs_perf_corr": cost_perf,
        "time_to_hire_vs_perf_corr":    time_hire_perf,
    }


# ══════════════════════════════════════════════
# Overview / Dashboard stats
# ══════════════════════════════════════════════

def get_overview_stats() -> dict:
    df = get_df()
    return {
        "total_employees":      int(len(df)),
        "departments":          sorted(df["Department"].dropna().unique().tolist()) if "Department" in df.columns else [],
        "avg_performance":      _safe(df["Performance_Rating"].mean()),
        "avg_engagement":       _safe(df["Employee_Engagement_Score"].mean()) if "Employee_Engagement_Score" in df.columns else None,
        "attrition_rate_pct":   _safe((df["Employee_Resignation_Status"] == "Yes").mean() * 100) if "Employee_Resignation_Status" in df.columns else None,
        "dept_employee_count":  df["Department"].value_counts().to_dict() if "Department" in df.columns else {},
        "avg_perf_by_dept":     {k: _safe(v) for k, v in df.groupby("Department")["Performance_Rating"].mean().to_dict().items()} if "Department" in df.columns else {},
        "training_distribution": df["Training_Program"].value_counts().to_dict() if "Training_Program" in df.columns else {},
    }
