import json
from hashlib import md5
from pathlib import Path
from time import perf_counter
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="Credit Card Fraud Sentinel | AI Risk Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "credit_card_fraud_pipeline.pkl"
)

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time"] + PCA_COLUMNS + ["Amount"]

TOP_SIGNAL_PCA = ["V14", "V4", "V7", "V12", "V11", "V16", "V17", "V10"]
REMAINING_PCA_LOW = [f"V{i}" for i in range(1, 16) if f"V{i}" not in TOP_SIGNAL_PCA]
REMAINING_PCA_HIGH = [f"V{i}" for i in range(16, 29) if f"V{i}" not in TOP_SIGNAL_PCA]


def _make_txn(overrides: dict) -> dict:
    base = {col: 0.0 for col in FEATURE_COLUMNS}
    base["Time"] = 52400.0
    base["Amount"] = 42.50
    base.update(overrides)
    return base


TRANSACTION_PRESETS = {
    "Legitimate Retail Purchase": _make_txn(
        {
            "Time": 52400.0,
            "Amount": 42.50,
            "V1": 1.19,
            "V2": 0.26,
            "V3": 0.17,
            "V4": 0.45,
            "V12": 0.15,
            "V14": 0.12,
            "V17": 0.05,
        }
    ),
    "Borderline Suspicious Transfer": _make_txn(
        {
            "Time": 91200.0,
            "Amount": 489.00,
            "V1": -1.45,
            "V2": 1.12,
            "V3": -1.80,
            "V4": 2.35,
            "V7": -1.10,
            "V10": -1.95,
            "V11": 1.65,
            "V12": -2.40,
            "V14": -2.95,
            "V17": -1.40,
        }
    ),
    "High-Risk Anomalous Swipe": _make_txn(
        {
            "Time": 406.0,
            "Amount": 2125.87,
            "V1": -2.31,
            "V2": 1.95,
            "V3": -4.60,
            "V4": 4.99,
            "V7": -2.53,
            "V10": -4.77,
            "V11": 3.20,
            "V12": -5.90,
            "V14": -7.28,
            "V16": -3.14,
            "V17": -5.83,
        }
    ),
}

DEFAULT_FORM_VALUES = dict(TRANSACTION_PRESETS["Legitimate Retail Purchase"])

SAMPLE_BATCH = [
    {"Txn_ID": "TXN-101 (Retail Coffee)", **TRANSACTION_PRESETS["Legitimate Retail Purchase"]},
    {"Txn_ID": "TXN-102 (Grocery POS)", **_make_txn({"Time": 64120.0, "Amount": 118.40, "V1": -0.96, "V3": 1.79, "V4": -0.86, "V14": 0.22})},
    {"Txn_ID": "TXN-103 (Late-Night Wire)", **TRANSACTION_PRESETS["Borderline Suspicious Transfer"]},
    {"Txn_ID": "TXN-104 (Card-Not-Present)", **_make_txn({"Time": 14200.0, "Amount": 790.00, "V4": 3.40, "V10": -3.10, "V12": -3.85, "V14": -4.90, "V17": -2.60})},
    {"Txn_ID": "TXN-105 (High-Risk Swipe)", **TRANSACTION_PRESETS["High-Risk Anomalous Swipe"]},
    {"Txn_ID": "TXN-106 (Small Utility)", **_make_txn({"Time": 112300.0, "Amount": 19.99, "V1": 1.10, "V2": -0.15, "V4": 0.18, "V14": 0.35})},
]

MODEL_BENCHMARKS = [
    ("Tuned SMOTE (0.1) + XGBoost (Deployed)", "0.8673*", "0.78*", "ROC-AUC: 0.9782 · Recall: 87% · Selected"),
    ("SMOTE (0.5) + XGBoost (3-Fold CV)", "0.8201", "0.4527", "n_estimators=100, max_depth=4"),
    ("Baseline Logistic Regression (No SMOTE, CV)", "0.7537", "0.7404", "Linear baseline (imbalanced)"),
    ("SMOTE (0.5) + Logistic Regression (CV)", "0.7515", "0.1885", "High false-positive trade-off"),
]


def inject_custom_css() -> None:
    """Inject modern cyber-glass dark theme CSS and keyframe animations."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --bg-deep: #060913;
  --glass-bg: rgba(15, 23, 42, 0.64);
  --glass-border: rgba(148, 163, 184, 0.16);
  --cyan: #00e5ff;
  --emerald: #10b981;
  --amber: #f59e0b;
  --rose: #ff3b5c;
  --text-main: #f1f5f9;
  --text-dim: #94a3b8;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 12% 10%, rgba(0, 229, 255, 0.11), transparent 36%),
    radial-gradient(circle at 88% 12%, rgba(255, 59, 92, 0.10), transparent 38%),
    radial-gradient(circle at 50% 95%, rgba(139, 92, 246, 0.08), transparent 40%),
    linear-gradient(180deg, #050811 0%, #090e1d 100%);
  color: var(--text-main);
}

[data-testid="stHeader"] {
  background: rgba(6, 9, 19, 0.45);
  backdrop-filter: blur(10px);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(10, 15, 30, 0.96) 0%, rgba(7, 10, 20, 0.98) 100%);
  border-right: 1px solid rgba(148, 163, 184, 0.12);
}

.block-container {
  padding-top: 1.4rem;
  padding-bottom: 2.5rem;
  max-width: 1440px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--glass-bg);
  border: 1px solid var(--glass-border) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(16px);
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  transition: border-color 0.25s ease, box-shadow 0.25s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(0, 229, 255, 0.28) !important;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  background: rgba(15, 23, 42, 0.7);
  padding: 6px;
  border-radius: 14px;
  border: 1px solid rgba(148, 163, 184, 0.14);
}

.stTabs [data-baseweb="tab"] {
  border-radius: 10px;
  padding: 8px 14px;
  color: var(--text-dim);
  font-weight: 600;
  font-size: 0.85rem;
}

.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(0, 229, 255, 0.2), rgba(255, 59, 92, 0.20)) !important;
  color: #ffffff !important;
  border: 1px solid rgba(0, 229, 255, 0.4) !important;
  box-shadow: 0 0 18px rgba(0, 229, 255, 0.16);
}

.stButton > button {
  border-radius: 12px;
  border: 1px solid rgba(148, 163, 184, 0.2);
  background: rgba(15, 23, 42, 0.78);
  color: #e2e8f0;
  font-weight: 600;
  transition: all 0.22s ease;
}

.stButton > button:hover {
  border-color: rgba(0, 229, 255, 0.6);
  color: #ffffff;
  box-shadow: 0 0 20px rgba(0, 229, 255, 0.2);
  transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #00c6ff 0%, #0284c7 45%, #7c3aed 100%) !important;
  border: 1px solid rgba(0, 229, 255, 0.65) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  letter-spacing: 0.02em;
  box-shadow: 0 8px 26px rgba(0, 198, 255, 0.28);
}

.stButton > button[kind="primary"]:hover {
  box-shadow: 0 10px 32px rgba(0, 229, 255, 0.46) !important;
  transform: translateY(-2px);
}

@keyframes pulseDot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(1.25); }
}

@keyframes radarSpin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

@keyframes gaugeSweep {
  from { stroke-dashoffset: 377; }
}

.hero-shell {
  position: relative;
  overflow: hidden;
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(17, 24, 39, 0.72));
  border: 1px solid rgba(0, 229, 255, 0.24);
  border-radius: 22px;
  padding: 22px 28px;
  margin-bottom: 1.25rem;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}

.hero-flex {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
}

.live-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(0, 229, 255, 0.1);
  border: 1px solid rgba(0, 229, 255, 0.32);
  color: #67e8f9;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  margin-bottom: 10px;
}

.live-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #00e5ff;
  box-shadow: 0 0 10px #00e5ff;
  animation: pulseDot 1.8s infinite ease-in-out;
}

.hero-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 2.0rem;
  font-weight: 700;
  line-height: 1.15;
  margin: 0 0 6px 0;
  background: linear-gradient(90deg, #ffffff 0%, #67e8f9 55%, #fda4af 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-sub {
  color: #94a3b8;
  font-size: 0.93rem;
  margin: 0;
  max-width: 680px;
}

.runtime-pill {
  background: rgba(6, 9, 19, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 14px;
  padding: 12px 16px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: #cbd5e1;
  min-width: 245px;
}

.panel-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #38bdf8;
  font-weight: 700;
  margin-bottom: 4px;
}

.panel-heading {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.22rem;
  font-weight: 700;
  color: #f8fafc;
  margin: 0 0 12px 0;
}

.standby-card {
  background: linear-gradient(160deg, rgba(15, 23, 42, 0.8), rgba(9, 13, 26, 0.92));
  border: 1px dashed rgba(0, 229, 255, 0.34);
  border-radius: 20px;
  padding: 46px 28px;
  text-align: center;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.38);
}

.radar-ring {
  width: 96px;
  height: 96px;
  margin: 0 auto 18px auto;
  border-radius: 50%;
  border: 2px solid rgba(0, 229, 255, 0.25);
  border-top-color: #00e5ff;
  border-right-color: #ff3b5c;
  animation: radarSpin 2.4s linear infinite;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 0 28px rgba(0, 229, 255, 0.16);
}

.radar-core {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: radial-gradient(circle, #00e5ff, #0284c7);
  box-shadow: 0 0 16px #00e5ff;
}

.gauge-card {
  background: linear-gradient(160deg, rgba(15, 23, 42, 0.85), rgba(9, 13, 26, 0.92));
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 20px;
  padding: 20px 22px 18px 22px;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.42);
}

.gauge-grid {
  display: grid;
  grid-template-columns: 230px 1fr;
  gap: 18px;
  align-items: center;
}

@media (max-width: 900px) {
  .gauge-grid { grid-template-columns: 1fr; }
}

.status-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 13px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  margin-bottom: 10px;
}

.profile-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
}

.profile-tag {
  background: rgba(148, 163, 184, 0.1);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 8px;
  padding: 3px 9px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #cbd5e1;
}

.kpi-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin-top: 14px;
}

@media (max-width: 768px) {
  .kpi-row { grid-template-columns: 1fr; }
}

.kpi-box {
  background: rgba(6, 9, 19, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 14px;
  padding: 11px 12px;
}

.kpi-title {
  font-size: 0.71rem;
  color: #94a3b8;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.kpi-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.12rem;
  font-weight: 700;
  color: #f8fafc;
  margin-top: 3px;
}

.shap-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.shap-item {
  background: rgba(6, 9, 19, 0.56);
  border: 1px solid rgba(148, 163, 184, 0.11);
  border-radius: 12px;
  padding: 9px 12px;
}

.shap-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.83rem;
  margin-bottom: 6px;
}

.shap-name {
  font-weight: 600;
  color: #e2e8f0;
}

.shap-val-tag {
  color: #94a3b8;
  margin-left: 6px;
  font-size: 0.79rem;
}

.shap-score {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  font-weight: 700;
}

.bar-track {
  position: relative;
  height: 7px;
  background: rgba(148, 163, 184, 0.14);
  border-radius: 999px;
  overflow: hidden;
}

.bar-fill-risk {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #fb7185, #ff3b5c);
  box-shadow: 0 0 12px rgba(255, 59, 92, 0.55);
}

.bar-fill-safe {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #10b981, #00e5ff);
  box-shadow: 0 0 12px rgba(0, 229, 255, 0.45);
}

.whatif-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 10px;
}

@media (max-width: 768px) {
  .whatif-grid { grid-template-columns: 1fr; }
}

.whatif-card {
  background: rgba(6, 9, 19, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 12px 14px;
  transition: transform 0.2s ease, border-color 0.2s ease;
}

.whatif-card:hover {
  transform: translateY(-2px);
  border-color: rgba(0, 229, 255, 0.4);
}

.whatif-title {
  font-size: 0.85rem;
  font-weight: 700;
  color: #f8fafc;
  margin-bottom: 4px;
}

.whatif-sub {
  font-size: 0.76rem;
  color: #94a3b8;
  margin-bottom: 8px;
}

.whatif-nums {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-family: 'JetBrains Mono', monospace;
}

.bench-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
}

.bench-table th {
  text-align: left;
  padding: 10px 12px;
  color: #94a3b8;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  text-transform: uppercase;
  border-bottom: 1px solid rgba(148, 163, 184, 0.18);
}

.bench-table td {
  padding: 10px 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.08);
  color: #e2e8f0;
}

.bench-highlight td {
  background: rgba(0, 229, 255, 0.08);
  color: #ffffff;
  font-weight: 600;
}
</style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(path: Path):
    """Load and cache the trained SMOTE + XGBoost fraud detection pipeline."""
    return joblib.load(path)


def init_session_state() -> None:
    """Initialize all 30 transaction features in standby mode with no pre-baked scores."""
    if "initialized" not in st.session_state:
        for key, val in DEFAULT_FORM_VALUES.items():
            st.session_state[f"inp_{key}"] = float(val)
        st.session_state["has_predicted"] = False
        st.session_state["live_auto_update"] = True
        st.session_state["active_preset"] = None
        st.session_state["paste_raw_text"] = ""
        st.session_state["paste_error"] = ""
        st.session_state["initialized"] = True


def apply_preset(preset_name: str) -> None:
    """Populate all 30 transaction fields from an archetype and trigger live inference."""
    preset = TRANSACTION_PRESETS[preset_name]
    for key, val in preset.items():
        st.session_state[f"inp_{key}"] = float(val)
    st.session_state["active_preset"] = preset_name
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True
    st.session_state["paste_error"] = ""


def trigger_prediction() -> None:
    """Activate live fraud scoring from the current 30-feature input vector."""
    st.session_state["active_preset"] = "Custom Transaction"
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True


def reset_to_standby() -> None:
    """Reset inputs to baseline retail defaults and return panel to standby mode."""
    for key, val in DEFAULT_FORM_VALUES.items():
        st.session_state[f"inp_{key}"] = float(val)
    st.session_state["active_preset"] = None
    st.session_state["has_predicted"] = False
    st.session_state["run_now"] = False
    st.session_state["paste_error"] = ""
    st.session_state.pop("last_result", None)


def load_pasted_vector() -> None:
    """Parse pasted JSON dict or 30-value CSV row into the 30 input fields."""
    raw = st.session_state.get("paste_raw_text", "").strip()
    if not raw:
        st.session_state["paste_error"] = "Paste a JSON object or 30 comma-separated numbers first."
        return

    try:
        if raw.startswith("{"):
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("JSON payload must be an object mapping feature names to numbers.")
            for col in FEATURE_COLUMNS:
                if col in parsed:
                    st.session_state[f"inp_{col}"] = float(parsed[col])
        else:
            parts = [p.strip() for p in raw.replace("\t", ",").split(",") if p.strip() != ""]
            if len(parts) == 31:
                parts = parts[:30]
            if len(parts) != 30:
                raise ValueError(
                    f"Expected 30 numeric values (Time, V1..V28, Amount), received {len(parts)}."
                )
            for col, val_str in zip(FEATURE_COLUMNS, parts):
                st.session_state[f"inp_{col}"] = float(val_str)

        st.session_state["paste_error"] = ""
        st.session_state["active_preset"] = "Pasted Vector"
        st.session_state["has_predicted"] = True
        st.session_state["run_now"] = True
    except Exception as exc:
        st.session_state["paste_error"] = f"Invalid vector format: {exc}"


def build_input_df(row: dict) -> pd.DataFrame:
    """Build a single-row DataFrame matching exact pipeline schema (Time, V1..V28, Amount)."""
    ordered = {col: float(row[col]) for col in FEATURE_COLUMNS}
    return pd.DataFrame([ordered], columns=FEATURE_COLUMNS)


def format_elapsed_clock(seconds: float) -> str:
    """Format elapsed seconds from first dataset transaction into Day + HH:MM."""
    total_sec = max(0, int(round(seconds)))
    day = 1 + (total_sec // 86400)
    rem = total_sec % 86400
    hrs = rem // 3600
    mins = (rem % 3600) // 60
    return f"Day {day} · {hrs:02d}:{mins:02d}"


def profile_hash(raw_row: dict, threshold: float) -> str:
    """Return a short deterministic fingerprint for the current 30-feature transaction."""
    payload = "|".join(f"{k}={raw_row[k]:.4f}" for k in FEATURE_COLUMNS) + f"|thr={threshold:.2f}"
    return md5(payload.encode("utf-8")).hexdigest()[:6].upper()


def compute_shap_drivers(model, input_df: pd.DataFrame, raw_row: dict) -> list[dict]:
    """Compute exact per-transaction TreeSHAP log-odds contributions across all 30 features."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(input_df)
    encoded_names = list(preprocessor.get_feature_names_out())
    contribs = classifier.get_booster().predict(
        xgb.DMatrix(transformed), pred_contribs=True
    )[0][:-1]

    drivers = []
    for enc_name, val in zip(encoded_names, contribs):
        feat_name = enc_name.split("__", 1)[1] if "__" in enc_name else enc_name
        raw_val = float(raw_row[feat_name])
        if feat_name == "Amount":
            val_str = f"${raw_val:,.2f}"
        elif feat_name == "Time":
            val_str = f"{raw_val:,.0f}s"
        else:
            val_str = f"{raw_val:+.2f}"

        shap_val = float(val)
        drivers.append(
            {
                "feature": feat_name,
                "value": val_str,
                "shap": shap_val,
                "abs_shap": abs(shap_val),
            }
        )

    drivers.sort(key=lambda d: d["abs_shap"], reverse=True)
    return drivers[:8]


def compute_stress_scenarios(
    model, raw_row: dict, base_prob: float, threshold: float
) -> list[dict]:
    """Evaluate counterfactual perturbations directly through the fraud pipeline."""
    candidates = [
        (
            "Neutralize V14 Anomaly",
            "Reset V14 to 0.00 (neutral PCA mean)",
            dict(raw_row, V14=0.0),
        ),
        (
            "Neutralize V4 & V12",
            "Reset V4 and V12 signals to 0.00",
            dict(raw_row, V4=0.0, V12=0.0),
        ),
        (
            "Micro-Purchase ($15)",
            "Replay exact PCA vector at Amount = $15.00",
            dict(raw_row, Amount=15.0),
        ),
        (
            "High-Ticket Spike ($2,500)",
            "Stress-test exact PCA vector at Amount = $2,500.00",
            dict(raw_row, Amount=2500.0),
        ),
    ]

    results = []
    for title, desc, mod_row in candidates:
        df_mod = build_input_df(mod_row)
        new_prob = float(model.predict_proba(df_mod)[0][1])
        delta_pts = (new_prob - base_prob) * 100.0
        results.append(
            {
                "title": title,
                "desc": desc,
                "new_prob": new_prob,
                "delta_pts": delta_pts,
                "clears_alert": base_prob >= threshold and new_prob < threshold,
            }
        )
    return results


def compute_v14_amount_sweep(model, raw_row: dict) -> pd.DataFrame:
    """Simulate fraud probability across V14 (-10..+2) at 3 transaction amount tiers."""
    v14_vals = [-10.0, -8.0, -6.0, -4.5, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    tiers = [("$25 (Micro)", 25.0), ("$250 (Mid)", 250.0), ("$2,500 (High)", 2500.0)]
    rows = []
    labels = []
    for label, amt in tiers:
        for v14 in v14_vals:
            mod = dict(raw_row, V14=v14, Amount=amt)
            rows.append([float(mod[col]) for col in FEATURE_COLUMNS])
            labels.append((label, v14))

    batch_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    probs = model.predict_proba(batch_df)[:, 1]
    return pd.DataFrame(
        {
            "V14 Component": [lbl[1] for lbl in labels],
            "Amount Tier": [lbl[0] for lbl in labels],
            "Fraud Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
        }
    )


def score_batch_dataframe(model, df_in: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Validate 30-feature credit card transaction DataFrame and score fraud risk."""
    df = df_in.copy()
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    work = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if work.isnull().any().any():
        bad_cols = [c for c in FEATURE_COLUMNS if work[c].isnull().any()]
        raise ValueError(f"Non-numeric or missing values found in: {', '.join(bad_cols[:6])}")

    probs = model.predict_proba(work)[:, 1]
    flagged = probs >= threshold

    out = pd.DataFrame()
    if "Txn_ID" in df.columns:
        out["Txn_ID"] = df["Txn_ID"]
    out["Amount ($)"] = np.round(work["Amount"].to_numpy(), 2)
    out["V14"] = np.round(work["V14"].to_numpy(), 2)
    out["V4"] = np.round(work["V4"].to_numpy(), 2)
    out["V12"] = np.round(work["V12"].to_numpy(), 2)
    out["Fraud_Prob (%)"] = np.round(probs * 100.0, 2)
    out["Alert_Status"] = np.where(flagged, "FRAUD ALERT (1)", "CLEARED (0)")
    return out.sort_values("Fraud_Prob (%)", ascending=False).reset_index(drop=True)


def render_hero_banner(active: bool, latency_ms: float | None, q_hash: str) -> None:
    """Render top fraud detection command-center banner."""
    if active and latency_ms is not None:
        status_pill = f"LIVE RISK SCREENING · {latency_ms:.1f} MS · TXN #{q_hash}"
        right_panel = (
            f'<div class="runtime-pill">'
            f'<div style="color:#67e8f9;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            f'<div>State: <span style="color:#10b981;">ACTIVE</span></div>'
            f'<div>Txn Hash: <span style="color:#fff;">#{q_hash}</span></div>'
            f'<div>Latency: <span style="color:#fff;">{latency_ms:.2f} ms</span></div>'
            f'</div>'
        )
    else:
        status_pill = "STANDBY MODE · AWAITING TRANSACTION VECTOR"
        right_panel = (
            '<div class="runtime-pill">'
            '<div style="color:#94a3b8;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            '<div>State: <span style="color:#f59e0b;">STANDBY</span></div>'
            '<div>Pipeline: <span style="color:#fff;">SMOTE + XGBoost</span></div>'
            '<div>Score: <span style="color:#64748b;">Not yet run</span></div>'
            '</div>'
        )

    st.markdown(
        f"""
<div class="hero-shell">
<div class="hero-flex">
<div>
<div class="live-pill"><span class="live-dot"></span>{status_pill}</div>
<h1 class="hero-title">Credit Card Fraud Sentinel</h1>
<p class="hero-sub">Real-time transaction screening powered by RobustScaler, SMOTE(0.1) + Tuned XGBoost, per-transaction TreeSHAP log-odds attribution, and live anomaly stress-testing.</p>
</div>
{right_panel}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_standby_card() -> None:
    """Render clean standby radar panel before the first transaction is screened."""
    st.markdown(
        """
<div class="standby-card">
<div class="radar-ring"><div class="radar-core"></div></div>
<div class="panel-kicker" style="margin-bottom:8px;">ZERO PRE-BAKED SCORES · READY FOR SCREENING</div>
<h2 style="font-family:'Space Grotesk',sans-serif;font-size:1.45rem;color:#f8fafc;margin:0 0 10px 0;">
Awaiting Transaction Vector
</h2>
<p style="color:#94a3b8;font-size:0.93rem;max-width:460px;margin:0 auto 16px auto;line-height:1.55;">
Configure the transaction amount, timestamp, and PCA signals on the left and press
<strong style="color:#67e8f9;">Screen Transaction for Fraud</strong>, or load a preset pattern in the sidebar.
</p>
<div style="display:inline-flex;gap:10px;flex-wrap:wrap;justify-content:center;">
<span class="profile-tag">Live Fraud Gauge</span>
<span class="profile-tag">30-Feature TreeSHAP</span>
<span class="profile-tag">Threshold Tuning</span>
<span class="profile-tag">Batch CSV Screening</span>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_gauge_card(prob: float, threshold: float, raw_row: dict) -> None:
    """Render animated SVG fraud probability gauge + financial exposure KPIs."""
    pct = prob * 100.0
    is_fraud = prob >= threshold
    arc_len = 377.0
    dash_offset = arc_len * (1.0 - min(max(prob, 0.0), 1.0))

    if is_fraud:
        accent = "#ff3b5c"
        glow = "rgba(255, 59, 92, 0.55)"
        badge_bg = "rgba(255, 59, 92, 0.14)"
        badge_border = "rgba(255, 59, 92, 0.45)"
        badge_text = "FRAUD ALERT · BLOCK / STEP-UP"
        decision = "FLAGGED"
    elif prob >= max(0.20, threshold * 0.55):
        accent = "#f59e0b"
        glow = "rgba(245, 158, 11, 0.45)"
        badge_bg = "rgba(245, 158, 11, 0.14)"
        badge_border = "rgba(245, 158, 11, 0.42)"
        badge_text = "ELEVATED ANOMALY · CHALLENGE"
        decision = "REVIEW"
    else:
        accent = "#10b981"
        glow = "rgba(16, 185, 129, 0.48)"
        badge_bg = "rgba(16, 185, 129, 0.14)"
        badge_border = "rgba(16, 185, 129, 0.42)"
        badge_text = "LEGITIMATE · APPROVE"
        decision = "CLEARED"

    amt = float(raw_row["Amount"])
    expected_loss = amt * prob
    clock_str = format_elapsed_clock(float(raw_row["Time"]))

    html = f"""
<div class="gauge-card">
<div class="gauge-grid">
<div style="text-align:center;">
<svg viewBox="0 0 280 165" width="230" height="140" style="overflow:visible;">
<defs>
<filter id="neonGlow" x="-30%" y="-30%" width="160%" height="160%">
<feDropShadow dx="0" dy="0" stdDeviation="6" flood-color="{glow}" />
</filter>
</defs>
<path d="M 20 145 A 120 120 0 0 1 260 145" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="18" stroke-linecap="round"/>
<path d="M 20 145 A 120 120 0 0 1 260 145" fill="none" stroke="{accent}" stroke-width="18" stroke-linecap="round"
stroke-dasharray="{arc_len:.1f}" stroke-dashoffset="{dash_offset:.1f}" filter="url(#neonGlow)"
style="animation: gaugeSweep 0.7s cubic-bezier(0.22, 1, 0.36, 1);"/>
<text x="140" y="114" text-anchor="middle" fill="#f8fafc" font-family="JetBrains Mono, monospace" font-size="34" font-weight="700">{pct:.1f}%</text>
<text x="140" y="138" text-anchor="middle" fill="#94a3b8" font-family="Inter, sans-serif" font-size="11" letter-spacing="1.6" font-weight="600">FRAUD PROBABILITY</text>
</svg>
</div>
<div>
<div class="status-badge" style="background:{badge_bg};border:1px solid {badge_border};color:{accent};">{badge_text}</div>
<div style="font-size:0.9rem;color:#cbd5e1;line-height:1.45;">
Model output: <strong style="color:#fff;">{'Fraud (Class 1)' if is_fraud else 'Normal (Class 0)'}</strong> at
<strong style="color:#fff;">{threshold*100:.0f}%</strong> cutoff · Legitimate confidence <strong style="color:#fff;">{(1.0-prob)*100:.2f}%</strong>.
</div>
<div class="profile-tags">
<span class="profile-tag">${amt:,.2f}</span>
<span class="profile-tag">{clock_str}</span>
<span class="profile-tag">V14={raw_row['V14']:+.2f}</span>
<span class="profile-tag">V4={raw_row['V4']:+.2f}</span>
<span class="profile-tag">V12={raw_row['V12']:+.2f}</span>
</div>
<div class="kpi-row">
<div class="kpi-box">
<div class="kpi-title">Transaction Amount</div>
<div class="kpi-num">${amt:,.2f}</div>
</div>
<div class="kpi-box">
<div class="kpi-title">Expected Exposure</div>
<div class="kpi-num" style="color:{accent};">${expected_loss:,.2f}</div>
</div>
<div class="kpi-box">
<div class="kpi-title">Decision Gate</div>
<div class="kpi-num" style="font-size:0.98rem;padding-top:3px;color:{accent};">{decision}</div>
</div>
</div>
</div>
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def render_shap_bars(drivers: list[dict]) -> None:
    """Render per-transaction TreeSHAP log-odds attribution bars."""
    max_abs = max((d["abs_shap"] for d in drivers), default=0.1) or 0.1
    items_html = []
    for d in drivers:
        width_pct = min(100.0, max(6.0, (d["abs_shap"] / max_abs) * 100.0))
        is_risk = d["shap"] >= 0
        bar_cls = "bar-fill-risk" if is_risk else "bar-fill-safe"
        score_color = "#ff5c7a" if is_risk else "#34d399"
        direction = "pushes fraud" if is_risk else "legit signal"
        items_html.append(
            f'<div class="shap-item">'
            f'<div class="shap-meta">'
            f'<div><span class="shap-name">{d["feature"]}</span><span class="shap-val-tag">({d["value"]})</span></div>'
            f'<div class="shap-score" style="color:{score_color};">{d["shap"]:+.2f} · {direction}</div>'
            f'</div>'
            f'<div class="bar-track"><div class="{bar_cls}" style="width:{width_pct:.1f}%;"></div></div>'
            f'</div>'
        )
    st.markdown(
        '<div class="shap-list">' + "".join(items_html) + "</div>",
        unsafe_allow_html=True,
    )


def render_stress_cards(scenarios: list[dict]) -> None:
    """Render live counterfactual stress-test cards."""
    cards = []
    for sc in scenarios:
        delta = sc["delta_pts"]
        delta_color = "#10b981" if delta < 0 else ("#ff5c7a" if delta > 0 else "#94a3b8")
        badge = (
            '<span style="color:#00e5ff;font-size:0.7rem;font-weight:700;">CLEARS ALERT ✓</span>'
            if sc["clears_alert"]
            else '<span style="color:#94a3b8;font-size:0.7rem;">RISK SHIFT</span>'
        )
        cards.append(
            f'<div class="whatif-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
            f'<span class="whatif-title">{sc["title"]}</span>{badge}'
            f'</div>'
            f'<div class="whatif-sub">{sc["desc"]}</div>'
            f'<div class="whatif-nums">'
            f'<span style="color:#f8fafc;font-size:1.05rem;font-weight:700;">{sc["new_prob"]*100:.1f}% risk</span>'
            f'<span style="color:{delta_color};font-size:0.88rem;font-weight:700;">{delta:+.1f} pts</span>'
            f'</div>'
            f'</div>'
        )
    st.markdown(
        '<div class="whatif-grid">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    init_session_state()

    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`.")
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(
            f"Failed to load fraud detection pipeline: {exc}\n\n"
            "Ensure `scikit-learn==1.6.1`, `imbalanced-learn==0.13.0`, and `xgboost==2.1.4` are installed."
        )
        st.stop()

    with st.sidebar:
        st.markdown(
            '<div class="panel-kicker">TRANSACTION ARCHETYPES</div>'
            '<div style="font-size:0.84rem;color:#94a3b8;margin-bottom:10px;">Load & screen a transaction pattern in one click, or customize all 30 features.</div>',
            unsafe_allow_html=True,
        )
        for preset_name in TRANSACTION_PRESETS:
            is_active = st.session_state.get("active_preset") == preset_name
            icon = "🛡️" if "Legitimate" in preset_name else ("⚡" if "Borderline" in preset_name else "🚨")
            st.button(
                f"{icon} {preset_name}",
                key=f"btn_{preset_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=apply_preset,
                args=(preset_name,),
            )

        st.button(
            "🔄 Reset to Standby",
            key="btn_reset_standby",
            width="stretch",
            on_click=reset_to_standby,
        )

        st.divider()
        st.markdown('<div class="panel-kicker">ALERT & DECISION SETTINGS</div>', unsafe_allow_html=True)
        live_auto = st.checkbox(
            "Live Auto-Recalculate after query",
            key="live_auto_update",
            help="When enabled, adjusting any slider or PCA field updates the fraud score immediately.",
        )
        threshold_pct = st.slider(
            "Fraud Alert Threshold (%)",
            min_value=5,
            max_value=95,
            value=50,
            step=5,
            help="Lower thresholds catch more fraud (higher Recall) at the cost of extra manual reviews.",
        )
        threshold = threshold_pct / 100.0
        st.caption("Pipeline: RobustScaler(Time, Amount) → SMOTE(0.1) → XGBoost (150 trees)")

    hero_slot = st.empty()
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">30-FEATURE TRANSACTION VECTOR (TIME + V1..V28 + AMOUNT)</div>'
                '<div class="panel-heading">Transaction & PCA Signal Controls</div>',
                unsafe_allow_html=True,
            )

            tab_core, tab_pca1, tab_pca2, tab_paste = st.tabs(
                [
                    "💳 Amount & Top Signals",
                    "🧬 PCA V1–V15",
                    "🔬 PCA V16–V28",
                    "📋 Quick Paste",
                ]
            )

            with tab_core:
                t1, t2 = st.columns(2)
                with t1:
                    st.number_input(
                        "Amount ($)",
                        min_value=0.0,
                        max_value=30000.0,
                        step=10.0,
                        format="%.2f",
                        key="inp_Amount",
                    )
                with t2:
                    st.number_input(
                        "Time (Seconds elapsed)",
                        min_value=0.0,
                        max_value=172800.0,
                        step=600.0,
                        format="%.0f",
                        key="inp_Time",
                    )

                st.caption(
                    f"Clock offset: **{format_elapsed_clock(float(st.session_state['inp_Time']))}** · "
                    "Top 8 high-split PCA anomaly components below:"
                )
                s1, s2 = st.columns(2)
                for idx, col in enumerate(TOP_SIGNAL_PCA):
                    target_col = s1 if idx % 2 == 0 else s2
                    with target_col:
                        st.slider(
                            col,
                            min_value=-15.0,
                            max_value=15.0,
                            step=0.05,
                            key=f"inp_{col}",
                        )

            with tab_pca1:
                st.caption("Remaining anonymized PCA components V1–V15 (mean ≈ 0.00).")
                p1_left, p1_right = st.columns(2)
                for idx, col in enumerate(REMAINING_PCA_LOW):
                    target_col = p1_left if idx % 2 == 0 else p1_right
                    with target_col:
                        st.number_input(
                            col,
                            min_value=-30.0,
                            max_value=30.0,
                            step=0.1,
                            format="%.2f",
                            key=f"inp_{col}",
                        )

            with tab_pca2:
                st.caption("Remaining anonymized PCA components V16–V28 (mean ≈ 0.00).")
                p2_left, p2_right = st.columns(2)
                for idx, col in enumerate(REMAINING_PCA_HIGH):
                    target_col = p2_left if idx % 2 == 0 else p2_right
                    with target_col:
                        st.number_input(
                            col,
                            min_value=-30.0,
                            max_value=30.0,
                            step=0.1,
                            format="%.2f",
                            key=f"inp_{col}",
                        )

            with tab_paste:
                st.caption(
                    "Paste a JSON dict (`{\"Time\": 406, \"V14\": -7.2, \"Amount\": 2125}`) or 30 comma-separated floats (`Time, V1..V28, Amount`)."
                )
                st.text_area(
                    "Vector Payload",
                    height=120,
                    placeholder='{"Time": 406, "V14": -7.28, "V4": 4.99, "V12": -5.90, "Amount": 2125.87}',
                    key="paste_raw_text",
                    label_visibility="collapsed",
                )
                st.button(
                    "📥 Load Vector & Screen",
                    key="btn_load_paste",
                    width="stretch",
                    on_click=load_pasted_vector,
                )
                if st.session_state.get("paste_error"):
                    st.error(st.session_state["paste_error"])

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.button(
                "🛡️ Screen Transaction for Fraud",
                key="btn_predict_now",
                type="primary",
                width="stretch",
                on_click=trigger_prediction,
            )

        raw_row = {col: float(st.session_state[f"inp_{col}"]) for col in FEATURE_COLUMNS}
        cur_hash = profile_hash(raw_row, threshold)

        has_predicted = st.session_state.get("has_predicted", False)
        run_now = st.session_state.pop("run_now", False)

        if has_predicted and (live_auto or run_now or "last_result" not in st.session_state):
            t0 = perf_counter()
            input_df = build_input_df(raw_row)
            fraud_prob = float(model.predict_proba(input_df)[0][1])
            drivers = compute_shap_drivers(model, input_df, raw_row)
            scenarios = compute_stress_scenarios(model, raw_row, fraud_prob, threshold)
            sweep_df = compute_v14_amount_sweep(model, raw_row)
            latency_ms = (perf_counter() - t0) * 1000.0
            st.session_state["last_result"] = {
                "hash": cur_hash,
                "raw_row": raw_row,
                "threshold": threshold,
                "fraud_prob": fraud_prob,
                "drivers": drivers,
                "scenarios": scenarios,
                "sweep_df": sweep_df,
                "latency_ms": latency_ms,
            }

    last_res = st.session_state.get("last_result") if st.session_state.get("has_predicted") else None
    is_stale = bool(last_res and last_res["hash"] != cur_hash and not live_auto)

    with hero_slot:
        render_hero_banner(
            active=last_res is not None,
            latency_ms=last_res["latency_ms"] if last_res else None,
            q_hash=last_res["hash"] if last_res else cur_hash,
        )

    if last_res is not None:
        if is_stale:
            st.warning(
                "Transaction inputs updated while Live Auto-Recalculate is off — click **🛡️ Screen Transaction for Fraud** to refresh risk score."
            )
        with left_col:
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-kicker">COUNTERFACTUAL STRESS TEST</div>'
                    '<div class="panel-heading">Anomaly Neutralization & Amount Replay</div>',
                    unsafe_allow_html=True,
                )
                render_stress_cards(last_res["scenarios"])

        with right_col:
            render_gauge_card(
                last_res["fraud_prob"],
                last_res["threshold"],
                last_res["raw_row"],
            )
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-kicker">REAL-TIME TREESHAP LOG-ODDS ATTRIBUTION</div>'
                    '<div class="panel-heading">Top 8 Drivers For This Transaction</div>',
                    unsafe_allow_html=True,
                )
                render_shap_bars(last_res["drivers"])
    else:
        with right_col:
            render_standby_card()

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        tab_sweep, tab_batch, tab_bench = st.tabs(
            [
                "📈 Live V14 × Amount Sensitivity Curve",
                "📂 Batch Fraud Screening (CSV)",
                "🏆 Model Benchmarking Suite",
            ]
        )

        with tab_sweep:
            if last_res is not None:
                st.caption(
                    f"Simulated fraud probability for txn #{last_res['hash']} as PCA component V14 shifts from -10 to +2 across 3 transaction amounts."
                )
                chart = (
                    alt.Chart(last_res["sweep_df"])
                    .mark_line(point=True, strokeWidth=3)
                    .encode(
                        x=alt.X("V14 Component:Q", scale=alt.Scale(domain=[-10, 2])),
                        y=alt.Y("Fraud Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color(
                            "Amount Tier:N",
                            scale=alt.Scale(
                                domain=["$25 (Micro)", "$250 (Mid)", "$2,500 (High)"],
                                range=["#10b981", "#00e5ff", "#ff3b5c"],
                            ),
                        ),
                        tooltip=["Amount Tier", "V14 Component", "Fraud Probability (%)"],
                    )
                    .properties(height=280)
                    .configure(background="transparent")
                    .configure_axis(
                        gridColor="rgba(148, 163, 184, 0.12)",
                        labelColor="#94a3b8",
                        titleColor="#cbd5e1",
                    )
                    .configure_legend(labelColor="#e2e8f0", titleColor="#94a3b8")
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("Screen a transaction or select an archetype to generate the live V14 × Amount sensitivity curve.")

        with tab_batch:
            st.caption(
                "Batch-screen transactions with the 30-column schema (`Time, V1..V28, Amount`). Run the sample queue or upload a CSV."
            )
            b1, b2 = st.columns([1, 2])
            with b1:
                run_sample_batch = st.button("⚡ Screen Sample Queue (6 Txns)", width="stretch")
            with b2:
                uploaded_csv = st.file_uploader("Or upload Transactions CSV", type=["csv"], label_visibility="collapsed")

            batch_source = None
            if uploaded_csv is not None:
                try:
                    batch_source = pd.read_csv(uploaded_csv)
                except Exception as exc:
                    st.error(f"Could not read CSV file: {exc}")
            elif run_sample_batch:
                batch_source = pd.DataFrame(SAMPLE_BATCH)

            if batch_source is not None:
                try:
                    scored_df = score_batch_dataframe(model, batch_source, threshold)
                    flagged_count = int((scored_df["Alert_Status"] == "FRAUD ALERT (1)").sum())
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Transactions Screened", len(scored_df))
                    m2.metric("Fraud Alerts Flagged", flagged_count)
                    m3.metric("Highest Risk Score", f"{scored_df['Fraud_Prob (%)'].max():.2f}%")
                    st.dataframe(scored_df, width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Download Scored Transactions CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="credit_card_fraud_scored.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Batch screening failed: {exc}")

        with tab_bench:
            rows_html = []
            for idx, (m_name, pr_auc, f1_val, note) in enumerate(MODEL_BENCHMARKS):
                cls = "bench-highlight" if idx == 0 else ""
                rows_html.append(
                    f'<tr class="{cls}"><td>{m_name}</td><td>{pr_auc}</td><td>{f1_val}</td><td>{note}</td></tr>'
                )
            st.markdown(
                '<table class="bench-table">'
                "<thead><tr><th>Model</th><th>PR-AUC</th><th>Fraud F1-Score</th><th>Notes</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                '<div style="font-size:0.76rem;color:#64748b;margin-top:8px;">*Evaluated on held-out test set (56,962 transactions, 98 frauds: Precision 0.70, Recall 0.87, F1 0.78). Other rows reflect 3-Fold Stratified Cross-Validation means across 227,845 training transactions.</div>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
