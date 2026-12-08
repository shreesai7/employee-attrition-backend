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
try:
    # Works when deployed as a package (uvicorn app.main:app).
    from .recommendations import individual_recommendations, department_recommendations
except ImportError:
    # Works when main.py and recommendations.py are at the repository root.
    from recommendations import individual_recommendations, department_recommendations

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
# Supports both a root-level deployment and the ZIP's backend/app layout.
ROOT_MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
NESTED_MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
MODEL_PATH = ROOT_MODEL_PATH if ROOT_MODEL_PATH.exists() else NESTED_MODEL_PATH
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
            df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse dataset: {exc}")
    if df.empty or len(df.columns) == 0: raise HTTPException(400, "CSV has no data rows or columns.")
    if len(df.columns) > 200: raise HTTPException(400, "CSV has too many columns (maximum 200).")
    return df

def infer_and_convert(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    types = {}
    out = df.copy()
    for col in out.columns:
        raw = out[col]
        numeric = pd.to_numeric(raw.astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
        if raw.notna().sum() and (col in NUMERIC_FIELDS or numeric.notna().sum() / raw.notna().sum() >= 0.85):
            out[col] = numeric
            types[col] = "numeric"
        else:
            parsed = pd.to_datetime(raw, errors="coerce")
            if raw.notna().sum() and parsed.notna().sum() / raw.notna().sum() >= 0.85:
                types[col] = "date"
            else:
                types[col] = "categorical" if raw.nunique(dropna=True) <= min(50, max(10, len(raw) // 2)) else "text"
    return out, types

def validate_and_clean(original: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    original = original.loc[:, ~original.columns.astype(str).str.strip().str.lower().str.startswith("unnamed")]
    df = normalize_columns(original)
    actions, errors, warnings = [], [], []
    blank_cols = [str(c) for c in df.columns if str(c).startswith("unnamed")]
    if blank_cols:
        df = df.drop(columns=blank_cols); actions.append(f"Removed {len(blank_cols)} empty index/unnamed column(s).")
    if df.columns.duplicated().any(): errors.append("Column names must be unique after normalization.")
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count: actions.append(f"Found {duplicate_count} duplicate row(s); preserved them and excluded them only from summary calculations.")
    missing = {str(c): int(n) for c, n in df.isna().sum().items() if int(n) > 0}
    if missing: warnings.append("Missing values are present; calculations use available non-missing values and show denominators where applicable.")
    invalid_numeric = {}
    for col in NUMERIC_FIELDS.intersection(df.columns):
        raw = df[col]
        non_blank = raw.notna() & raw.astype("string").str.strip().ne("")
        parsed = pd.to_numeric(raw.astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
        invalid = int((non_blank & parsed.isna()).sum())
        if invalid:
            invalid_numeric[col] = invalid
    df, inferred_types = infer_and_convert(df)
    if invalid_numeric:
        warnings.append("Some values in numeric fields could not be parsed; they are treated as missing for calculations, not imputed.")
        actions.append("Converted invalid numeric values to missing in the in-memory analysis copy only.")
    if "attrition" in df.columns:
        df["attrition"] = df["attrition"].astype("string").str.strip().str.title()
        # Common HR status datasets use Active/Terminated instead of Yes/No.
        df["attrition"] = df["attrition"].replace({
            "Terminated": "Yes", "Terminated For Cause": "Yes", "Inactive": "Yes", "Left": "Yes",
            "Active": "No", "Current": "No", "Employed": "No", "Stayed": "No",
        })
        df.loc[df["attrition"].isin(["", "Nan", "None"]), "attrition"] = pd.NA
        unknown = sorted(set(df["attrition"].dropna().astype(str)) - {"Yes", "No"})
        if unknown: warnings.append(f"Attrition labels other than Yes/No were found: {', '.join(unknown[:8])}. Only Yes/No values are counted in historical metrics.")
    for col in ["department", "gender", "jobrole", "overtime", "businesstravel"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    if not len(df): errors.append("No rows remain for analysis.")
    report = {"valid": not errors, "rows": int(len(df)), "columns": list(df.columns), "errors": errors, "warnings": warnings, "cleaning_actions": actions or ["No cleaning transformations were required."], "missing_values_by_column": missing, "invalid_numeric_values_by_column": invalid_numeric, "duplicate_rows": duplicate_count, "attrition_labels_available": "attrition" in df.columns and bool(df["attrition"].isin(["Yes", "No"]).any()), "inferred_types": inferred_types, "recommended_group_columns": [c for c in df.columns if inferred_types.get(c) == "categorical" and 1 < df[c].nunique(dropna=True) <= 50]}
    return df, report

def train_attrition_model(df: pd.DataFrame) -> dict[str, Any]:
    """Train a transparent baseline only when the uploaded data supports it."""
    global ACTIVE_MODEL
    if "attrition" not in df.columns:
        return {"status": "not_trained", "prediction_available": False, "reason": "No recognized attrition/status column was found."}
    labeled = df.drop_duplicates().loc[df["attrition"].isin(["Yes", "No"])].copy()
    counts = labeled["attrition"].value_counts().to_dict()
    if len(labeled) < 20 or len(counts) < 2 or min(counts.values()) < 5:
        return {"status": "not_trained", "prediction_available": False, "reason": "At least 20 labeled rows and at least 5 examples of both Yes and No are required.", "training_rows": int(len(labeled)), "class_counts": {str(k): int(v) for k, v in counts.items()}}
    features = [c for c in MODEL_FEATURES if c in labeled.columns]
    if not features:
        return {"status": "not_trained", "prediction_available": False, "reason": "No supported employee features were found for training.", "training_rows": int(len(labeled)), "class_counts": {str(k): int(v) for k, v in counts.items()}}
    X, y = labeled[features], (labeled["attrition"] == "Yes").astype(int)
    numeric = [c for c in features if c in NUMERIC_FIELDS and pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in features if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    pipeline = Pipeline([("preprocess", ColumnTransformer(transformers=transformers)), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predicted = (probabilities >= 0.5).astype(int)
        metrics = {"accuracy": round(float(accuracy_score(y_test, predicted)), 3), "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predicted)), 3), "precision_yes": round(float(precision_score(y_test, predicted, zero_division=0)), 3), "recall_yes": round(float(recall_score(y_test, predicted, zero_division=0)), 3), "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 3)}
    except Exception as exc:
        return {"status": "not_trained", "prediction_available": False, "reason": f"Model validation could not be completed: {exc}", "training_rows": int(len(labeled)), "class_counts": {str(k): int(v) for k, v in counts.items()}}
    model_id = uuid.uuid4().hex[:12]
    bundle = {"pipeline": pipeline, "features": features, "model_id": model_id, "training_rows": int(len(labeled)), "class_counts": {str(k): int(v) for k, v in counts.items()}, "metrics": metrics}
    ACTIVE_MODEL = bundle
    try:
        joblib.dump(bundle, MODEL_PATH)
    except Exception:
        pass
    return {"status": "trained", "prediction_available": True, "model_id": model_id, "training_rows": int(len(labeled)), "class_counts": bundle["class_counts"], "features": features, "metrics": metrics, "warning": "This is a baseline statistical estimate, not a certainty or employment decision."}

def json_safe(value):
    if pd.isna(value): return None
    if hasattr(value, "item"): return value.item()
    return value

def department_analytics(df: pd.DataFrame, group_by: str | None = None) -> dict[str, Any]:
    # Duplicate rows remain visible in validation, but don't inflate workforce metrics.
    d = df.drop_duplicates().copy()
    total = len(d)
    has_attrition = "attrition" in d.columns and bool(d["attrition"].isin(["Yes", "No"]).any())
    leavers = int((d["attrition"] == "Yes").sum()) if has_attrition else None
    denominator = int(d["attrition"].isin(["Yes", "No"]).sum()) if has_attrition else 0
    rate = round(leavers / denominator * 100, 2) if has_attrition and denominator else None
    if group_by and group_by in d.columns:
        dept_col = group_by
    elif "department" in d.columns:
        dept_col = "department"
    else:
        # Make the workforce view useful for datasets that call the grouping
        # field something else (for example Division or BusinessUnit).
        candidates = [
            c for c in d.columns
            if d[c].dtype == "object" or str(d[c].dtype).startswith("string")
            if 1 < d[c].nunique(dropna=True) <= 50
        ]
        dept_col = candidates[0] if candidates else None
    departments = []
    if dept_col:
        for name, group in d.groupby(dept_col, dropna=False, observed=False):
            valid_attr = group["attrition"].isin(["Yes", "No"]) if has_attrition else pd.Series(False, index=group.index)
            n = len(group); left = int((group["attrition"] == "Yes").sum()) if has_attrition else None; denom = int(valid_attr.sum()) if has_attrition else 0
            row = {"department": "Unknown" if pd.isna(name) else str(name), "group": "Unknown" if pd.isna(name) else str(name), "employees": n, "leavers": left, "attrition_rate": round(left / denom * 100, 2) if has_attrition and denom else None, "attrition_denominator": denom}
            if "jobsatisfaction" in group.columns: row["jobsatisfaction_mean"] = round(float(group["jobsatisfaction"].mean()), 2) if group["jobsatisfaction"].notna().any() else None
            if "jobinvolvement" in group.columns: row["jobinvolvement_mean"] = round(float(group["jobinvolvement"].mean()), 2) if group["jobinvolvement"].notna().any() else None
            if "worklifebalance" in group.columns: row["worklifebalance_mean"] = round(float(group["worklifebalance"].mean()), 2) if group["worklifebalance"].notna().any() else None
            if "overtime" in group.columns:
                ot = group["overtime"].astype("string").str.strip().str.lower()
                valid_ot = ot.isin(["yes", "no", "true", "false", "1", "0"])
                ot_yes = ot.isin(["yes", "true", "1"])
                row["overtime_rate"] = round(float(ot_yes[valid_ot].mean() * 100), 2) if valid_ot.any() else None
                row["overtime_denominator"] = int(valid_ot.sum())
            departments.append(row)
        departments.sort(key=lambda x: x["employees"], reverse=True)
    gender = []
    if "gender" in d.columns:
        gender = [{"gender": str(k), "count": int(v)} for k, v in d["gender"].fillna("Unknown").value_counts(dropna=False).items()]
    role_counts = []
    if "jobrole" in d.columns:
        role_counts = [{"job_role": str(k), "count": int(v)} for k, v in d["jobrole"].fillna("Unknown").value_counts(dropna=False).items()]
    recommendations = department_recommendations(pd.DataFrame(departments), total, has_attrition) if dept_col else [{"title":"Department field unavailable","reason":"No recognizable Department column was supplied.","action":"Upload a dataset with a department field to compare departments; other available summary metrics can still be reviewed."}]
    numeric_summary = [{"column": c, "mean": round(float(d[c].mean()), 2), "median": round(float(d[c].median()), 2)} for c in d.select_dtypes(include="number").columns if d[c].notna().any()][:12]
    return {"kpis":{"total_employees":total,"historical_leavers":leavers,"historical_attrition_rate":rate,"attrition_labeled_records":denominator if has_attrition else None,"departments":len(departments) if dept_col else None},"group_by":dept_col,"available_metrics":{"department":bool(dept_col),"attrition":has_attrition,"gender":"gender" in d.columns,"job_role":"jobrole" in d.columns,"job_satisfaction":"jobsatisfaction" in d.columns},"department_metrics":departments,"gender_distribution":gender,"job_role_counts":role_counts,"numeric_summary":numeric_summary,"recommendations":recommendations,"notes":[f"Grouped workforce metrics use the '{dept_col}' column." if dept_col else "No suitable categorical grouping column was detected.","Historical attrition is descriptive and is not a prediction of future departures.","Exact duplicate rows are excluded from dashboard calculations; the original upload is not modified.","Rates use records with recognized Yes/No attrition labels as the denominator."]}

class EmployeePayload(BaseModel):
    employee: dict[str, Any] = Field(..., description="One employee's attributes; do not include an attrition outcome for prediction.")

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "employee-performance-attrition-api",
        "prediction_model": {
            "status": "trained" if ACTIVE_MODEL else "not_configured",
            "model_id": ACTIVE_MODEL.get("model_id") if ACTIVE_MODEL else None,
            "training_rows": ACTIVE_MODEL.get("training_rows") if ACTIVE_MODEL else None,
            "metrics": ACTIVE_MODEL.get("metrics") if ACTIVE_MODEL else None,
        },
        "recommendations": "transparent rule-based",
    }

@app.post("/api/employee/analyze")
def analyze_employee(payload: EmployeePayload):
    raw = payload.employee
    if not raw: raise HTTPException(422, "Provide at least one employee attribute.")
    employee = {normalize_name(k): v for k,v in raw.items()}
    # Alias map normalization makes frontend keys and dataset-like labels equivalent.
    for key in list(employee):
        canonical = next((k for k, aliases in ALIASES.items() if key in [normalize_name(a) for a in aliases]), key)
        if canonical != key and canonical not in employee: employee[canonical] = employee[key]
    issues = []
    for field in NUMERIC_FIELDS:
        if field in employee and employee[field] not in (None, ""):
            try: employee[field] = float(employee[field])
            except (ValueError, TypeError): issues.append(f"{field} must be numeric.")
    if issues: raise HTTPException(422, {"message":"Invalid employee fields.","errors":issues})
    if "age" in employee and employee["age"] is not None and not 16 <= employee["age"] <= 100: raise HTTPException(422, "Age must be between 16 and 100.")
    if "monthlyincome" in employee and employee["monthlyincome"] is not None and employee["monthlyincome"] < 0: raise HTTPException(422, "Monthly income cannot be negative.")
    attrs = {k:v for k,v in employee.items() if k != "attrition"}
    prediction = None
    model_message = "No dataset-trained model is available yet. Upload a labeled workforce dataset in Department-wise Analysis first."
    if ACTIVE_MODEL:
        frame = pd.DataFrame([{feature: attrs.get(feature) for feature in ACTIVE_MODEL["features"]}])
        try:
            probability = float(ACTIVE_MODEL["pipeline"].predict_proba(frame)[:, 1][0])
            prediction = {"label": "higher observed likelihood" if probability >= 0.5 else "lower observed likelihood", "probability": round(probability, 4), "model_id": ACTIVE_MODEL["model_id"], "metrics": ACTIVE_MODEL["metrics"]}
            model_message = "Prediction generated from the most recently uploaded labeled dataset. It is a statistical estimate, not a certainty."
        except Exception as exc:
            model_message = f"The trained model could not score this record: {exc}"
    return {"analysis_type":"individual_attribute_review", "prediction_available":prediction is not None, "prediction":prediction, "message":model_message, "observed_attributes":attrs, "recommendations":individual_recommendations(attrs), "limitations":["The prediction is learned from the uploaded dataset and may not generalize to other teams or periods.","A probability is not a causal explanation or a fact about the employee.","Use this output for supportive review, never as the sole basis for employment decisions."]}

@app.post("/api/csv/validate")
async def validate_csv(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() not in {".csv", ".xlsx", ".xls"}: raise HTTPException(400, "Upload a CSV or Excel file.")
    df = read_upload(await file.read(), file.filename); _, report = validate_and_clean(df)
    return report

@app.post("/api/analytics/department")
async def analyze_departments(file: UploadFile = File(...), group_by: str | None = Query(default=None)):
    if not file.filename or Path(file.filename).suffix.lower() not in {".csv", ".xlsx", ".xls"}: raise HTTPException(400, "Upload a CSV or Excel file.")
    original = read_upload(await file.read(), file.filename); df, report = validate_and_clean(original)
    if not report["valid"]: raise HTTPException(422, {"message":"Dataset validation failed.","validation":report})
    model = train_attrition_model(df)
    return {"validation":report,"analytics":department_analytics(df, group_by),"model":model}

@app.post("/api/recommendations/employee")
def recommend_employee(payload: EmployeePayload):
    return {"recommendations":individual_recommendations({normalize_name(k):v for k,v in payload.employee.items()})}
