"""
app.py
------
FastAPI backend for the Employee Analytics & Gemini AI Pipeline.

Run locally:
    uvicorn app:app --reload --port 8000

Endpoints:
    GET  /api/overview          – Dashboard summary stats
    GET  /api/section/{n}       – Pre-computed data for section n (1-7)
    POST /api/analyze/{n}       – Trigger Gemini AI analysis for section n
    POST /api/custom-query      – Free-form question against all data
"""

import os
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

import data_processor as dp
import gemini_client  as gc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading employee dataset …")
    _ = dp.get_df()          # warm the cache
    logger.info("Dataset ready.")
    yield


app = FastAPI(
    title="Employee Analytics API",
    description="AI-powered HR analytics pipeline using Gemini 1.5 Pro",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend as static files
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ──────────────────────────────────────────────
# Data fetchers per section
# ──────────────────────────────────────────────

SECTION_DATA = {
    1: dp.section1_skills_performance,
    2: dp.section2_training_mentorship,
    3: dp.section3_soft_skills,
    4: dp.section4_project_analysis,
    5: dp.section5_attrition,
    6: dp.section6_compensation,
    7: dp.section7_recruitment,
}

SECTION_ANALYZERS = {
    1: gc.analyze_skills_performance,
    2: gc.analyze_training_mentorship,
    3: gc.analyze_soft_skills,
    4: gc.analyze_project_performance,
    5: gc.analyze_attrition,
    6: gc.analyze_compensation,
    7: gc.analyze_recruitment,
}

SECTION_META = {
    1: {"title": "Employee Performance & Skill Analytics",  "icon": "🔍"},
    2: {"title": "Training, Mentorship & Development",      "icon": "📊"},
    3: {"title": "Behavioral & Soft Skills Intelligence",   "icon": "🧠"},
    4: {"title": "Project & Work Performance Analysis",     "icon": "💼"},
    5: {"title": "Attrition & Retention Intelligence",      "icon": "📉"},
    6: {"title": "Compensation & Benefits Analysis",        "icon": "💰"},
    7: {"title": "Recruitment & Hiring Effectiveness",      "icon": "🎯"},
}


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Employee Analytics API is running. Frontend not found."}


@app.get("/api/overview")
async def overview():
    """Return high-level dashboard statistics."""
    try:
        return {"success": True, "data": dp.get_overview_stats()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sections")
async def list_sections():
    """Return metadata for all 7 analysis sections."""
    return {"sections": [{"id": k, **v} for k, v in SECTION_META.items()]}


@app.get("/api/section/{section_id}")
async def get_section_data(section_id: int):
    """Return pre-computed structured data for the requested section."""
    if section_id not in SECTION_DATA:
        raise HTTPException(status_code=404, detail=f"Section {section_id} not found.")
    try:
        data = SECTION_DATA[section_id]()
        return {"success": True, "section": section_id, "data": data}
    except Exception as e:
        logger.error("Error in section %d data: %s", section_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/{section_id}")
async def analyze_section(section_id: int, x_gemini_key: str | None = Header(default=None)):
    """Trigger Gemini AI analysis for the requested section and return Markdown insights."""
    if section_id not in SECTION_ANALYZERS:
        raise HTTPException(status_code=404, detail=f"Section {section_id} not found.")
    # Allow API key override from request header (set by frontend)
    if x_gemini_key:
        os.environ["GEMINI_API_KEY"] = x_gemini_key
    try:
        raw_data = SECTION_DATA[section_id]()
        insight  = SECTION_ANALYZERS[section_id](raw_data)
        return {
            "success": True,
            "section": section_id,
            "title":   SECTION_META[section_id]["title"],
            "insight": insight,
        }
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error("Gemini error for section %d: %s", section_id, e)
        raise HTTPException(status_code=500, detail=str(e))


class CustomQueryRequest(BaseModel):
    question: str
    section_id: int | None = None   # Optional: restrict data to one section


@app.post("/api/custom-query")
async def custom_query(req: CustomQueryRequest, x_gemini_key: str | None = Header(default=None)):
    """Accept a free-form HR question and answer it using all available data."""
    if x_gemini_key:
        os.environ["GEMINI_API_KEY"] = x_gemini_key
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        if req.section_id and req.section_id in SECTION_DATA:
            data = SECTION_DATA[req.section_id]()
        else:
            # Merge all sections for full context
            data = {}
            for sid, fn in SECTION_DATA.items():
                data[SECTION_META[sid]["title"]] = fn()

        insight = gc.custom_query(data, req.question)
        return {"success": True, "question": req.question, "answer": insight}
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error("Custom query error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    df = dp.get_df()
    return {"status": "ok", "rows": len(df), "columns": len(df.columns)}
