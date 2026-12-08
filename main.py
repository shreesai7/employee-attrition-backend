from __future__ import annotations
import io, re, uuid, os
from pathlib import Path
from typing import Any
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from .recommendations import individual_recommendations, department_recommendations

app = FastAPI(title="Employee Performance and Attrition Analysis API", version="2.0.0", description="Schema-aware HR analytics and transparent rule-based recommendations.")
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://employee-performance-and-attrition-an.netlify.app").rstrip("/")
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    FRONTEND_URL,
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
ACTIVE_MODEL: dict[str, Any] | None = None

def load_saved_model() -> None:
    """Load the bundled baseline model so predictions survive API restarts."""
    global ACTIVE_MODEL
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            required = {"pipeline", "features", "model_id", "training_rows", "metrics"}
            if isinstance(bundle, dict) and required.issubset(bundle):
                ACTIVE_MODEL = bundle
        except Exception:
            ACTIVE_MODEL = None

load_saved_model()
ALIASES = {
    "department": ["department", "dept", "departmenttype", "team"],
    "attrition": ["attrition", "left", "employeeattrition", "turnover", "exitstatus", "churn", "employeestatus", "employmentstatus", "status"],
    "gender": ["gender", "sex", "gendercode"],
    "jobsatisfaction": ["jobsatisfaction", "jobsatisfactionrating", "satisfaction", "satisfactionscore"],
    "monthlyincome": ["monthlyincome", "income", "salary", "pay"],
    "age": ["age"],
    "employeenumber": ["employeenumber", "employeeid", "id", "employeecode"],
    "overtime": ["overtime"],
    "yearsatcompany": ["yearsatcompany", "tenure", "tenureyears"],
    "jobrole": ["jobrole", "role", "position", "jobtitle", "title"],
    "jobinvolvement": ["jobinvolvement"],
    "worklifebalance": ["worklifebalance", "worklifebalancescore"],
    "yearssincelastpromotion": ["yearssincelastpromotion"],
    "businesstravel": ["businesstravel"],
    "engagement_score": ["engagementscore", "engagement"],
    "performance_score": ["performancescore", "performancerating", "rating"],
    "training_cost": ["trainingcost"],
    "training_duration_days": ["trainingdurationdays", "trainingduration"],
}
NUMERIC_FIELDS = {"age", "monthlyincome", "jobsatisfaction", "yearsatcompany", "jobinvolvement", "worklifebalance", "yearssincelastpromotion", "performancerating", "performance_score", "engagement_score", "training_cost", "training_duration_days", "distancefromhome", "totalworkingyears", "trainingtimeslastyear", "joblevel", "stockoptionlevel", "numcompaniesworked", "environmentalsatisfaction", "relationshipsatisfaction"}
MODEL_FEATURES = ["age", "department", "jobrole", "monthlyincome", "jobsatisfaction", "yearsatcompany", "overtime", "jobinvolvement", "worklifebalance", "yearssincelastpromotion", "businesstravel", "engagement_score", "performance_score"]

def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Keep a readable canonical form while retaining unknown columns.
    used = set()
    names = []
    for original in out.columns:
        key = normalize_name(original)
        canonical = next((k for k, aliases in ALIASES.items() if key in [normalize_name(a) for a in aliases]), None)
        name = canonical or re.sub(r"[^a-zA-Z0-9]+", "_", str(original).strip()).strip("_").lower() or "column"
        if name in used: name = f"{name}_{sum(1 for item in names if item.startswith(name)) + 1}"
        used.add(name); names.append(name)
    out.columns = names
    return out

def read_upload(contents: bytes, filename: str) -> pd.DataFrame:
    if len(contents) > MAX_UPLOAD_BYTES: raise HTTPException(413, "Dataset exceeds the 15 MB upload limit.")
    try:
        suffix = Path(filename or "").suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(io.BytesIO(contents))
        else:
