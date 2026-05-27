"""
gemini_client.py
----------------
Thin wrapper around the Google Generative AI SDK.
Each public function accepts pre-computed data dicts and
returns a structured text insight from Gemini 3.0 Flash Preview.
"""

import os
import json
import logging
from typing import Any

import google.generativeai as genai

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Configure Gemini once
# ──────────────────────────────────────────────

def _get_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name="gemini-3-flash-preview",
        generation_config=genai.GenerationConfig(
            temperature=0.4,
            max_output_tokens=2048,
        ),
    )


# ──────────────────────────────────────────────
# Core call helper
# ──────────────────────────────────────────────

def _ask(system_context: str, data: dict, question: str) -> str:
    """Send a prompt to Gemini and return the text response."""
    model = _get_model()
    data_str = json.dumps(data, indent=2, default=str)
    prompt = f"""{system_context}

=== EMPLOYEE DATA SUMMARY ===
{data_str}

=== ANALYSIS REQUEST ===
{question}

Provide clear, structured insights with headings, bullet points where helpful,
and actionable recommendations. Base your analysis strictly on the data provided.
"""
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as exc:
        logger.error("Gemini API error: %s", exc)
        raise


SYSTEM_CTX = (
    "You are an expert HR Data Analyst and Organizational Psychologist. "
    "You analyse employee data to produce clear, evidence-based insights for "
    "HR leaders. You are analytical, empathetic, and precise. "
    "Format output in Markdown with ##, ###, - bullet points."
)

# ══════════════════════════════════════════════
# Section-level insight generators
# ══════════════════════════════════════════════

def analyze_skills_performance(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. Analyze how Technical_Skills, Communication_Skills, and Problem_Solving_Skills
   correlate with Performance_Rating and build a weighted scoring model.
2. Identify behavioral patterns that distinguish high (≥10) vs low (≤5) performers.
3. Describe the 'ideal employee' profile based on top 10% performers.
4. Flag any skill-performance inconsistencies you observe in the data.
"""
    )


def analyze_training_mentorship(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. Evaluate whether Professional Development Hours correlate with Performance and Promotions.
2. Assess the impact of Mentor_Rating on Internship Conversion and Performance.
3. Compare Basic vs Advanced vs None training programs and their effect on performance.
4. Predict which employee profiles would benefit most from advanced training.
"""
    )


def analyze_soft_skills(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. Cluster employees into behavioral profiles using soft skill ratings
   (Leadership, Teamwork, Adaptability, Creativity, Initiative).
2. Explain any contradictions between high Conflict_Resolution_Cases and low Teamwork scores.
3. Describe how Employee_Engagement_Score influences Job Satisfaction and Retention.
4. Identify blockers for employees with high initiative but low innovation contribution.
"""
    )


def analyze_project_performance(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. How do Project_Complexity and Project_Size influence Project_Outcome?
2. What skill combinations most reliably lead to successful project outcomes?
3. Compare performance profiles across Project_Roles (Manager, Developer, Analyst).
4. What patterns distinguish employees on successful vs failed projects?
"""
    )


def analyze_attrition(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. What factors most strongly predict Employee Resignation?
2. Build a risk profile of employees likely to resign.
3. Compare work-life balance, overtime, and engagement between resigned vs retained employees.
4. Provide department-level attrition insights and actionable retention strategies.
"""
    )


def analyze_compensation(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. Describe the relationship between Salary Increase %, Bonus %, and Performance Rating.
2. Identify the profile of potentially underpaid employees (high performance, low salary increase).
3. Do compensation benefits (stock options, insurance) correlate with lower attrition?
4. Recommend compensation strategy adjustments based on the data.
"""
    )


def analyze_recruitment(data: dict) -> str:
    return _ask(
        SYSTEM_CTX, data,
        """
1. Which Hiring Sources produce the highest performing and most retained employees?
2. How do Time_to_Hire and Recruitment_Cost correlate with performance and retention?
3. Recommend the most cost-effective and quality-optimised hiring channels.
"""
    )


def custom_query(data: dict, question: str) -> str:
    return _ask(SYSTEM_CTX, data, question)
