from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from model import DATA, MODEL, RESULTS, features

st.set_page_config(page_title="Laptop value estimator", page_icon="💻", layout="wide")
st.title("Laptop value estimator")
st.caption("Classical machine learning · historical euro prices · specifications in, estimate out")
if not MODEL.exists():
    st.error("Train the model first: python model.py")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


@st.cache_data
def load_data():
    return pd.read_csv(DATA, encoding="cp1252")


data = load_data()
report = pd.read_json(RESULTS, typ="series") if RESULTS.exists() else None
left, right = st.columns([1, 1.2])
with left:
    st.subheader("Choose a specification")
    example = st.selectbox("Start from a catalog example", data.index.tolist(), format_func=lambda i: f"{data.loc[i, 'Company']} {data.loc[i, 'Product']} · {data.loc[i, 'Ram']}")
    row = data.loc[example].copy()
    with st.form("laptop"):
        row["Company"] = st.selectbox("Brand", sorted(data.Company.dropna().unique()), index=sorted(data.Company.dropna().unique()).index(row.Company))
        row["TypeName"] = st.selectbox("Type", sorted(data.TypeName.dropna().unique()), index=sorted(data.TypeName.dropna().unique()).index(row.TypeName))
        a, b = st.columns(2)
        row["Inches"] = a.number_input("Display inches", 10.0, 20.0, float(row.Inches), step=0.1)
        row["Ram"] = f"{b.number_input('RAM GB', 2, 128, int(str(row.Ram).replace('GB','')))}GB"
        row["Cpu"] = st.selectbox("Processor", sorted(data.Cpu.dropna().unique()), index=sorted(data.Cpu.dropna().unique()).index(row.Cpu))
        row["Memory"] = st.selectbox("Storage", sorted(data.Memory.dropna().unique()), index=sorted(data.Memory.dropna().unique()).index(row.Memory))
        row["Gpu"] = st.selectbox("Graphics", sorted(data.Gpu.dropna().unique()), index=sorted(data.Gpu.dropna().unique()).index(row.Gpu))
        row["ScreenResolution"] = st.selectbox("Display", sorted(data.ScreenResolution.dropna().unique()), index=sorted(data.ScreenResolution.dropna().unique()).index(row.ScreenResolution))
        row["OpSys"] = st.selectbox("Operating system", sorted(data.OpSys.dropna().unique()), index=sorted(data.OpSys.dropna().unique()).index(row.OpSys))
        row["Weight"] = f"{st.number_input('Weight kg', 0.5, 6.0, float(str(row.Weight).replace('kg','')), step=0.1)}kg"
        run = st.form_submit_button("Estimate price", type="primary", use_container_width=True)
with right:
    st.subheader("Estimate")
    if run:
        estimate = float(load_model().predict(features(pd.DataFrame([row])))[0])
        st.metric("Estimated historical price", f"€{estimate:,.0f}")
        st.caption("This estimate reflects the source catalog, not today's retail price. Similar specifications can have different prices.")
    else:
        st.info("Adjust a laptop specification and select Estimate price.")
    if report is not None:
        holdout = report["holdout"]
        st.subheader("Measured on held-out laptops")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean absolute error", f"€{holdout['mae_eur']:,.0f}")
        m2.metric("RMSE", f"€{holdout['rmse_eur']:,.0f}")
        m3.metric("R²", f"{holdout['r2']:.3f}")
        st.caption(f"{report['test_rows']} held-out records; seed 42. These are sample test metrics, not a guarantee for new listings.")
