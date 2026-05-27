# EmpIQ — Employee Analytics Platform

> **End-to-end AI-powered HR analytics pipeline** built with FastAPI, Gemini 1.5 Pro, and a custom dark-mode dashboard.  
> Analyses 4,000 employee records across 7 analytical domains using LLM-driven reasoning.

---

## 📋 Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Data Flow / Workflow](#data-flow--workflow)
- [Features by Section](#features-by-section)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Tech Stack](#tech-stack)
- [Screenshots](#screenshots)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Browser (Frontend)                   │
│   index.html  ·  Chart.js  ·  Marked.js  ·  Vanilla JS │
└────────────────────────┬────────────────────────────────┘
                         │  HTTP / REST
┌────────────────────────▼────────────────────────────────┐
│              FastAPI Backend  (app.py)                  │
│   /api/overview  ·  /api/section/{n}                   │
│   /api/analyze/{n}  ·  /api/custom-query               │
└───────┬──────────────────────────┬──────────────────────┘
        │                          │
┌───────▼──────────┐   ┌───────────▼──────────────────────┐
│  data_processor  │   │        gemini_client.py           │
│  (pandas/numpy)  │   │  google-generativeai SDK          │
│  CSV → summaries │   │  Gemini 1.5 Pro  (7 analyzers +  │
│                  │   │  custom query)                    │
└───────┬──────────┘   └───────────┬──────────────────────┘
        │                          │
┌───────▼──────────┐   ┌───────────▼──────────────────────┐
│  Employee_Data   │   │       Google AI Studio            │
│  .csv  (4,000    │   │  (Gemini 1.5 Pro API endpoint)    │
│   rows, 95 cols) │   │                                   │
└──────────────────┘   └───────────────────────────────────┘
```

---

## Project Structure

```
employee-analytics/
│
├── backend/
│   ├── app.py                # FastAPI application · all REST endpoints
│   ├── data_processor.py     # CSV loading · pandas aggregations per section
│   └── gemini_client.py      # Gemini 1.5 Pro prompt builders + API calls
│
├── frontend/
│   └── index.html            # Single-page dashboard (HTML + CSS + JS)
│
├── data/
│   └── Employee_Data.csv     # Source dataset (4,000 rows · 95 columns)
│
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── start.sh                  # One-command launcher
└── README.md                 # This file
```

---

## Data Flow / Workflow

```
                         ┌─────────────────────┐
                         │   Employee_Data.csv  │
                         │   4,000 rows · 95    │
                         │   columns            │
                         └──────────┬──────────┘
                                    │  pd.read_csv()
                                    ▼
                     ┌──────────────────────────────┐
                     │      data_processor.py       │
                     │                              │
                     │  ┌─────────────────────────┐ │
                     │  │  Per-section aggregators│ │
                     │  │  (correlations, group-  │ │
                     │  │  by stats, quantiles)   │ │
                     │  └──────────┬──────────────┘ │
                     │             │  Python dict    │
                     └─────────────┼────────────────┘
                                   │
            ┌──────────────────────▼────────────────────────┐
            │                  app.py                       │
            │                                               │
            │  GET /api/overview      ─────► KPI stats      │
            │  GET /api/section/{n}   ─────► raw data dict  │
            │  POST /api/analyze/{n}  ─────► call Gemini ─┐ │
            │  POST /api/custom-query ─────► call Gemini ─┘ │
            └──────────────┬────────────────────────────────┘
                           │ JSON  (CORS enabled)
            ┌──────────────▼────────────────────────────────┐
            │              index.html (Browser)             │
            │                                               │
            │  Chart.js ──► KPI cards + 4 charts            │
            │  Data cards ─► aggregated tables per section  │
            │  "Run Analysis" ──────────────────────────────┤
            │         │                                     │
            │  ┌──────▼──────────────────────────────────┐ │
            │  │  POST /api/analyze/{n}                  │ │
            │  │       + X-Gemini-Key header             │ │
            │  └──────────────────┬────────────────────┘  │ │
            │                     │                        │
            └─────────────────────┼────────────────────────┘
                                  │
                     ┌────────────▼──────────────┐
                     │     gemini_client.py       │
                     │                            │
                     │  System prompt +           │
                     │  section data (JSON) +     │
                     │  analytical questions      │
                     │              │             │
                     │              ▼             │
                     │  google.generativeai SDK   │
                     │  model = gemini-1.5-pro    │
                     └────────────┬───────────────┘
                                  │
                     ┌────────────▼───────────────┐
                     │  Google AI API             │
                     │  gemini-1.5-pro            │
                     │  temperature=0.4           │
                     │  max_tokens=2048           │
                     └────────────┬───────────────┘
                                  │  Markdown text
                     ┌────────────▼───────────────┐
                     │  Browser renders via        │
                     │  marked.js → HTML           │
                     └─────────────────────────────┘
```

---

## Features by Section

| # | Section | Data Computed | Gemini Analysis |
|---|---------|--------------|-----------------|
| 1 | **Performance & Skills** | Skill-performance correlations, high/low performer stats, ideal employee profile | Weighted scoring model, behavioral patterns, skill anomaly detection |
| 2 | **Training & Mentorship** | Dev hours correlations, training program effect by type, mentor rating vs performance | Training ROI, mentor impact, advanced training candidates |
| 3 | **Behavioral Intelligence** | Soft skill statistics, engagement correlations, conflict vs teamwork analysis | Behavioral cluster profiles, engagement drivers, innovation blockers |
| 4 | **Project Performance** | Outcomes by complexity/size, performance by role, skill means per outcome | Skill-to-success model, role comparisons, project risk patterns |
| 5 | **Attrition & Retention** | Overall & dept-level attrition rates, resigned vs retained comparison | Resignation risk profiles, retention strategy recommendations |
| 6 | **Compensation** | Salary/bonus/performance correlations, underpaid employee count, benefit-attrition links | Pay equity insights, compensation strategy, benefits effectiveness |
| 7 | **Recruitment** | Performance & attrition by hiring source, cost/time-to-hire correlations | Best hiring channel ROI, recruitment optimization recommendations |
| ∞ | **Custom AI Query** | Full dataset merged from all 7 sections | Open-ended Gemini reasoning on any HR question |

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Gemini API key ([get one free](https://aistudio.google.com/app/apikey))

### 1. Clone / Download

```bash
git clone https://github.com/your-org/employee-analytics.git
cd employee-analytics
```

### 2. Place your data

```bash
cp /path/to/Employee_Data.csv data/Employee_Data.csv
```

### 3. Launch

```bash
chmod +x start.sh
./start.sh
```

The script will:
- Create a Python virtual environment
- Install all dependencies from `requirements.txt`
- Start the FastAPI server on `http://localhost:8000`

### 4. Open the Dashboard

Navigate to **http://localhost:8000** in your browser.

Enter your Gemini API key when prompted, then click **"Run Gemini Analysis"** on any section.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/overview` | Dashboard KPIs and summary statistics |
| `GET` | `/api/sections` | Metadata for all 7 sections |
| `GET` | `/api/section/{n}` | Pre-computed data dict for section n (1–7) |
| `POST`| `/api/analyze/{n}` | Trigger Gemini AI analysis for section n |
| `POST`| `/api/custom-query` | Free-form HR question → Gemini answer |
| `GET` | `/api/health` | Health check |
| `GET` | `/docs` | Swagger interactive API documentation |

### Example: Get Section Data

```bash
curl http://localhost:8000/api/section/1
```

### Example: Run AI Analysis

```bash
curl -X POST http://localhost:8000/api/analyze/5 \
  -H "X-Gemini-Key: YOUR_API_KEY"
```

### Example: Custom Query

```bash
curl -X POST http://localhost:8000/api/custom-query \
  -H "Content-Type: application/json" \
  -H "X-Gemini-Key: YOUR_API_KEY" \
  -d '{"question": "Which department has the highest attrition risk and why?"}'
```

---

## Configuration

Edit `.env` (copied from `.env.example`):

```env
GEMINI_API_KEY=your_key_here      # Can also be set via browser UI
DATA_FILE_PATH=./data/Employee_Data.csv
HOST=0.0.0.0
PORT=8000
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **AI / LLM** | Google Gemini 1.5 Pro via `google-generativeai` SDK |
| **Backend** | FastAPI · Uvicorn · Python 3.10+ |
| **Data Processing** | Pandas 2.x · NumPy |
| **Frontend** | Vanilla HTML/CSS/JavaScript |
| **Charts** | Chart.js 4 |
| **Markdown** | Marked.js |
| **Fonts** | DM Serif Display + DM Sans (Google Fonts) |
| **Config** | python-dotenv |

---

## Dataset Columns Reference

Key columns used across the 7 sections:

```
Employee_ID, Department, Job_Title, Performance_Rating
Technical_Skills_Rating, Communication_Skills_Rating, Problem_Solving_Skills_Rating
Leadership_Qualities_Rating, Teamwork_Skills_Rating, Initiative_Rating
Adaptability_Rating, Creativity_Rating, Employee_Engagement_Score
Professional_Development_Hours, Training_Program, Mentor_Rating, Mentor_Experience_Level
Project_Complexity, Project_Size, Project_Role, Project_Outcome
Employee_Resignation_Status, Employee_Work_Life_Balance_Rating, Overtime_Hours_Per_Week
Annual_Salary_Increase_Percentage, Performance_Bonus_Percentage
Employee_Stock_Options, Employee_Health_Insurance_Coverage
Hiring_Source, Time_to_Hire, Recruitment_Cost
```

---

## License

MIT — free for personal and commercial use.
D:\Quantiphi_Genai\start.ps1