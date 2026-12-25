from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from fastapi.responses import FileResponse
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "quickcart_merged_dataset.csv"
MODEL_PATH = ROOT / "models" / "quickcart_stockout_model.pkl"

app = FastAPI(title="QuickCart Stockout Risk API", version="1.0.0")
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "index.html")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and historical records once per serverless instance.
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# Recreate exactly the engineered input columns used during model training.
df["reorder_gap"] = df["reorder_point"] - df["closing_stock"]
df["days_of_cover_ratio"] = df["days_of_cover"] / df["lead_time_days_expected"].replace(0, np.nan)
df["day_of_month"] = df["date"].dt.day
festival_start = pd.Timestamp("2026-10-22")
df["days_since_festival_start"] = (df["date"] - festival_start).dt.days

df = df.sort_values(["store_id", "sku_id", "date"]).copy()
reorder_numeric = (
    df["reorder_placed"].astype(str).str.lower().map(
        {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0}
    ).fillna(0)
)
df["is_recent_reorder"] = (
    reorder_numeric.groupby([df["store_id"], df["sku_id"]])
    .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).max())
    .fillna(0).astype(int)
)

DROP_COLUMNS = [
    "stockout_risk", "date", "city_display", "event_name", "supplier_name",
    "sku_name", "categories_supplied", "lead_time_days_actual", "reorder_placed"
]


def model_input(row: pd.DataFrame) -> pd.DataFrame:
    return row.drop(columns=DROP_COLUMNS, errors="ignore")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "QuickCart Stockout Risk API"}


@app.get("/api/overview")
def overview():
    counts = df["stockout_risk"].value_counts().to_dict()
    total = int(len(df))
    return {
        "total_records": total,
        "stores": int(df["store_id"].nunique()),
        "skus": int(df["sku_id"].nunique()),
        "suppliers": int(df["supplier_id"].nunique()),
        "risk_counts": {k: int(v) for k, v in counts.items()},
        "risk_percentages": {k: round(float(v) * 100 / total, 2) for k, v in counts.items()},
        "daily": [
            {"date": str(day.date()), "Safe": int(group.eq("Safe").sum()),
             "At-Risk": int(group.eq("At-Risk").sum()), "Imminent": int(group.eq("Imminent").sum())}
            for day, group in df.groupby("date")["stockout_risk"]
        ],
        "note": "Risk distribution is the observed historical dataset distribution, not live inventory."
    }


@app.get("/api/options")
def options():
    stores = df[["store_id", "city"]].drop_duplicates().sort_values("store_id")
    skus = df[["sku_id", "sku_name", "category"]].drop_duplicates().sort_values("sku_id")
    dates = sorted(df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    return {
        "stores": stores.to_dict(orient="records"),
        "skus": skus.to_dict(orient="records"),
        "dates": dates
    }


@app.get("/api/predict")
def predict(store_id: str, sku_id: str, date: str):
    try:
        selected_date = pd.to_datetime(date)
    except Exception:
        raise HTTPException(status_code=400, detail="Date must use YYYY-MM-DD format.")

    match = df[(df["store_id"].astype(str) == str(store_id)) &
               (df["sku_id"].astype(str) == str(sku_id)) &
               (df["date"] == selected_date)]
    if match.empty:
        raise HTTPException(status_code=404, detail="No inventory record found for that store, SKU and date.")

    row = match.iloc[[0]]
    X = model_input(row)
    prediction = str(model.predict(X)[0])
    probabilities = {}
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(X)[0]
        probabilities = {str(label): round(float(prob) * 100, 2)
                         for label, prob in zip(model.classes_, raw)}

    details = {
        "store_name": f"Store {row.iloc[0]['store_id']} · {row.iloc[0]['city']}",
        "sku_name": str(row.iloc[0]["sku_name"]),
        "category": str(row.iloc[0]["category"]),
        "date": selected_date.strftime("%Y-%m-%d"),
        "closing_stock": float(row.iloc[0]["closing_stock"]),
        "days_of_cover": float(row.iloc[0]["days_of_cover"]),
        "expected_lead_time": float(row.iloc[0]["lead_time_days_expected"]),
    }
    actions = {
        "Safe": "Continue routine inventory monitoring.",
        "At-Risk": "Review replenishment timing and monitor stock levels closely.",
        "Imminent": "Prioritize replenishment and verify supplier delivery status."
    }
    return {"prediction": prediction, "probabilities": probabilities,
            "details": details, "recommended_action": actions.get(prediction, "Review inventory.")}
