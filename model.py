"""Feature extraction and classical regression for laptop prices."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "laptop_price.csv"
MODEL = ROOT / "models" / "laptop_price.joblib"
RESULTS = ROOT / "models" / "evaluation.json"


def _storage_gb(value: str, kind: str) -> float:
    total = 0.0
    for amount, unit, label in re.findall(r"(\d+(?:\.\d+)?)\s*(TB|GB)\s*(SSD|HDD|Flash Storage|Hybrid)", str(value), re.I):
        if label.lower() == kind.lower():
            total += float(amount) * (1024 if unit.upper() == "TB" else 1)
    return total


def features(raw: pd.DataFrame) -> pd.DataFrame:
    """Transform raw catalog fields identically during training and inference."""
    out = pd.DataFrame(index=raw.index)
    for name in ("Company", "TypeName", "OpSys"):
        out[name] = raw[name].fillna("Unknown").astype(str).str.strip()
    out["Inches"] = pd.to_numeric(raw["Inches"], errors="coerce")
    out["RamGB"] = pd.to_numeric(raw["Ram"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    out["WeightKG"] = pd.to_numeric(raw["Weight"].astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")
    resolution = raw["ScreenResolution"].astype(str)
    xy = resolution.str.extract(r"(\d{3,4})x(\d{3,4})").apply(pd.to_numeric, errors="coerce")
    out["PPI"] = np.sqrt(xy[0] ** 2 + xy[1] ** 2) / out["Inches"].replace(0, np.nan)
    out["Touchscreen"] = resolution.str.contains("Touchscreen", case=False, na=False).astype(int)
    out["IPS"] = resolution.str.contains("IPS", case=False, na=False).astype(int)
    cpu = raw["Cpu"].fillna("Unknown").astype(str)
    out["CpuBrand"] = cpu.str.split().str[0]
    out["CpuFamily"] = cpu.str.extract(r"(Core i[3579]|Ryzen [3579]|Celeron|Pentium|A\d+|Atom|Xeon)", flags=re.I)[0].fillna("Other")
    out["CpuGHz"] = pd.to_numeric(cpu.str.extract(r"([\d.]+)\s*GHz", flags=re.I)[0], errors="coerce")
    out["GpuBrand"] = raw["Gpu"].fillna("Unknown").astype(str).str.split().str[0]
    for kind, name in (("SSD", "SSD_GB"), ("HDD", "HDD_GB"), ("Flash Storage", "Flash_GB"), ("Hybrid", "Hybrid_GB")):
        out[name] = raw["Memory"].map(lambda value: _storage_gb(value, kind))
    return out


def train() -> dict:
    raw = pd.read_csv(DATA, encoding="cp1252")
    raw = raw.drop_duplicates(subset=[c for c in raw.columns if c != "laptop_ID"])
    raw = raw.loc[pd.to_numeric(raw["Price_euros"], errors="coerce").notna()]
    x = features(raw)
    y = raw["Price_euros"].astype(float)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    numerical = x.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in x.columns if c not in numerical]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    candidates = {
        "median": DummyRegressor(strategy="median"),
        "random_forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=-1),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    cv = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", prep), ("regressor", estimator)])
        score = cross_validate(pipe, x_train, y_train, cv=folds, scoring={"mae": "neg_mean_absolute_error", "r2": "r2"}, n_jobs=1)
        cv[name] = {"mae_mean_eur": float(-score["test_mae"].mean()), "mae_std_eur": float(score["test_mae"].std()), "r2_mean": float(score["test_r2"].mean())}
    best = min((name for name in candidates if name != "median"), key=lambda name: cv[name]["mae_mean_eur"])
    final = Pipeline([("prep", prep), ("regressor", candidates[best])]).fit(x_train, y_train)
    pred = final.predict(x_test)
    report = {
        "source_rows": int(len(raw)), "train_rows": int(len(x_train)), "test_rows": int(len(x_test)),
        "selected_model": best, "cross_validation": cv,
        "holdout": {"mae_eur": float(mean_absolute_error(y_test, pred)), "rmse_eur": float(np.sqrt(mean_squared_error(y_test, pred))), "r2": float(r2_score(y_test, pred))},
        "dataset_url": "https://github.com/arigourumsah/Laptop_Price_Prediction/blob/main/data/raw/laptop_price.csv",
        "note": "Illustrative historical catalog estimate, not a current market quote.",
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
