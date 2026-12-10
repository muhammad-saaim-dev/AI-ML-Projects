from hashlib import md5
from pathlib import Path
from time import perf_counter
import altair as alt
import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="California House Price Predictor | AI Valuation Studio",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "house_price_pipeline.pkl"
)

RAW_FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

ENGINEERED_FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + [
    "RoomsPerHousehold",
    "BedroomsRatio",
    "PopulationPerHousehold",
]

FEATURE_LABELS = {
    "MedInc": "Median Income",
    "HouseAge": "House Age",
    "AveRooms": "Avg Rooms / Household",
    "AveBedrms": "Avg Bedrooms / Household",
    "Population": "Block Population",
    "AveOccup": "Avg Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "RoomsPerHousehold": "Rooms / Household Ratio",
    "BedroomsRatio": "Bedrooms Ratio",
    "PopulationPerHousehold": "Population / Household",
}

DEFAULT_INPUTS = {
    "MedInc": 4.5,
    "HouseAge": 25,
    "AveRooms": 5.5,
    "AveBedrms": 1.1,
    "Population": 1200,
    "AveOccup": 2.8,
    "Latitude": 34.05,
    "Longitude": -118.25,
}

PRESET_PROFILES = {
    "Los Angeles Suburb (Mid-Range)": {
        "MedInc": 5.2,
        "HouseAge": 30,
        "AveRooms": 5.8,
        "AveBedrms": 1.08,
        "Population": 1150,
        "AveOccup": 2.6,
        "Latitude": 34.14,
        "Longitude": -118.14,
    },
    "Bay Area Luxury Home (High-Income)": {
        "MedInc": 11.5,
        "HouseAge": 24,
        "AveRooms": 7.6,
        "AveBedrms": 1.12,
        "Population": 850,
        "AveOccup": 2.4,
        "Latitude": 37.44,
        "Longitude": -122.14,
    },
}

CA_METRO_ANCHORS = [
    {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194},
    {"name": "San Jose / Bay Area", "lat": 37.3382, "lon": -121.8863},
    {"name": "Los Angeles", "lat": 34.0522, "lon": -118.2437},
    {"name": "San Diego", "lat": 32.7157, "lon": -117.1611},
    {"name": "Sacramento", "lat": 38.5816, "lon": -121.4944},
]

MODEL_BENCHMARKS = [
    ("Tuned XGBoost (Deployed)", "0.8487*", "$44,529*", "Adj R2: 0.8484 · MAE: $29,216"),
    ("XGBoost (5-Fold CV)", "0.8282", "$47,910", "Default Gradient Boosted"),
    ("Random Forest (5-Fold CV)", "0.8047", "$51,090", "100 Estimators"),
    ("Linear Regression (5-Fold CV)", "0.6115", "$72,050", "OLS Baseline"),
    ("Ridge Regression (5-Fold CV)", "0.6115", "$72,050", "L2 Regularized (alpha=1.0)"),
    ("Lasso Regression (5-Fold CV)", "0.6078", "$72,390", "L1 Regularized (alpha=0.01)"),
]


def inject_custom_css() -> None:
    """Inject modern cyber-glass dark theme CSS and keyframe animations."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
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
    radial-gradient(circle at 88% 12%, rgba(16, 185, 129, 0.11), transparent 38%),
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
  transition: border-color 0.25s ease;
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
  padding: 8px 16px;
  color: var(--text-dim);
  font-weight: 600;
  font-size: 0.88rem;
}

.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(0, 229, 255, 0.2), rgba(16, 185, 129, 0.22)) !important;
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
  background: linear-gradient(135deg, #00c6ff 0%, #0ea5e9 45%, #10b981 100%) !important;
  border: 1px solid rgba(0, 229, 255, 0.65) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  box-shadow: 0 8px 26px rgba(0, 198, 255, 0.26);
}

.stButton > button[kind="primary"]:hover {
  box-shadow: 0 10px 32px rgba(0, 229, 255, 0.45) !important;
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
  background: linear-gradient(90deg, #ffffff 0%, #67e8f9 55%, #6ee7b7 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-sub {
  color: #94a3b8;
  font-size: 0.93rem;
  margin: 0;
  max-width: 660px;
}

.runtime-pill {
  background: rgba(6, 9, 19, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 14px;
  padding: 12px 16px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: #cbd5e1;
  min-width: 240px;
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
  padding: 48px 28px;
  text-align: center;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.38);
}

.radar-ring {
  width: 92px;
  height: 92px;
  margin: 0 auto 18px auto;
  border-radius: 50%;
  border: 2px solid rgba(0, 229, 255, 0.25);
  border-top-color: #00e5ff;
  border-right-color: #10b981;
  animation: radarSpin 2.4s linear infinite;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 0 28px rgba(0, 229, 255, 0.16);
}

.radar-core {
  width: 20px;
  height: 20px;
  border-radius: 50%;
  background: radial-gradient(circle, #00e5ff, #10b981);
  box-shadow: 0 0 16px #00e5ff;
}

.val-card {
  background: linear-gradient(155deg, rgba(15, 23, 42, 0.88), rgba(9, 13, 26, 0.94));
  border: 1px solid rgba(0, 229, 255, 0.26);
  border-radius: 20px;
  padding: 22px 24px;
  box-shadow: 0 18px 42px rgba(0, 0, 0, 0.44);
}

.price-hero {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 2.75rem;
  font-weight: 700;
  line-height: 1.08;
  margin: 6px 0 8px 0;
  background: linear-gradient(90deg, #ffffff 0%, #67e8f9 65%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.status-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.06em;
}

.kpi-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin-top: 16px;
}

@media (max-width: 768px) {
  .kpi-row { grid-template-columns: 1fr; }
}

.kpi-box {
  background: rgba(6, 9, 19, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 14px;
  padding: 12px 14px;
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

.kpi-sub {
  font-size: 0.72rem;
  color: #64748b;
  margin-top: 2px;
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

.bar-fill-up {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #10b981, #00e5ff);
  box-shadow: 0 0 12px rgba(0, 229, 255, 0.45);
}

.bar-fill-down {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #fb7185, #f59e0b);
  box-shadow: 0 0 12px rgba(251, 113, 133, 0.45);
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
    """Load and cache the trained Scikit-Learn house price pipeline."""
    return joblib.load(path)


def init_session_state() -> None:
    """Seed widget session state in standby mode with zero pre-rendered scores."""
    if "initialized" not in st.session_state:
        for key, val in DEFAULT_INPUTS.items():
            st.session_state[f"inp_{key}"] = val
        st.session_state["has_predicted"] = False
        st.session_state["live_auto_update"] = True
        st.session_state["active_preset"] = None
        st.session_state["initialized"] = True


def apply_preset(preset_name: str) -> None:
    """Populate the 8 raw features from a preset archetype and trigger prediction."""
    preset = PRESET_PROFILES[preset_name]
    for key, val in preset.items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["active_preset"] = preset_name
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True


def trigger_prediction() -> None:
    """Activate live prediction mode from the current property parameters."""
    st.session_state["active_preset"] = "Custom District Query"
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True


def reset_to_standby() -> None:
    """Reset inputs to default values and return dashboard to standby mode."""
    for key, val in DEFAULT_INPUTS.items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["active_preset"] = None
    st.session_state["has_predicted"] = False
    st.session_state["run_now"] = False
    st.session_state.pop("last_result", None)


def compute_engineered_features(raw_row: dict) -> dict:
    """Compute exact housing ratio features required for summary & pipeline input."""
    ave_occup = max(float(raw_row["AveOccup"]), 0.01)
    ave_rooms = max(float(raw_row["AveRooms"]), 0.01)
    enriched = dict(raw_row)
    enriched["RoomsPerHousehold"] = float(raw_row["AveRooms"]) / ave_occup
    enriched["BedroomsRatio"] = float(raw_row["AveBedrms"]) / ave_rooms
    enriched["PopulationPerHousehold"] = float(raw_row["Population"]) / ave_occup
    return enriched


def build_model_input_df(model, enriched_row: dict) -> pd.DataFrame:
    """Build single-row DataFrame matching the exact column order expected by the model."""
    expected_cols = list(getattr(model, "feature_names_in_", []))
    if not expected_cols:
        expected_cols = (
            ENGINEERED_FEATURE_COLUMNS
            if getattr(model, "n_features_in_", 8) == 11
            else RAW_FEATURE_COLUMNS
        )
    ordered_row = {col: float(enriched_row[col]) for col in expected_cols}
    return pd.DataFrame([ordered_row], columns=expected_cols)


def profile_hash(raw_row: dict) -> str:
    """Return a short deterministic fingerprint for the current property query."""
    payload = "|".join(f"{k}={raw_row[k]}" for k in RAW_FEATURE_COLUMNS)
    return md5(payload.encode("utf-8")).hexdigest()[:6].upper()


def compute_shap_drivers(model, input_df: pd.DataFrame, enriched_row: dict) -> tuple[list[dict], float]:
    """Compute exact per-property TreeSHAP dollar contributions in USD."""
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    transformed = preprocessor.transform(input_df)
    contribs = regressor.get_booster().predict(
        xgb.DMatrix(transformed), pred_contribs=True
    )[0]

    cols = list(input_df.columns)
    bias_usd = float(contribs[-1]) * 100_000.0
    drivers = []
    for col, val in zip(cols, contribs[:-1]):
        usd_delta = float(val) * 100_000.0
        raw_val = enriched_row[col]
        if col == "MedInc":
            val_str = f"${raw_val * 10:,.0f}"
        elif col in ("Latitude", "Longitude"):
            val_str = f"{raw_val:.2f}°"
        elif col in ("HouseAge", "Population"):
            val_str = f"{raw_val:,.0f}"
        else:
            val_str = f"{raw_val:.2f}"

        drivers.append(
            {
                "feature": FEATURE_LABELS.get(col, col),
                "value": val_str,
                "usd_delta": usd_delta,
                "abs_usd": abs(usd_delta),
            }
        )

    drivers.sort(key=lambda d: d["abs_usd"], reverse=True)
    return drivers, bias_usd


def compute_income_curve(model, enriched_row: dict) -> pd.DataFrame:
    """Predict price trajectory across Median Income ($15k–$150k) for this property."""
    incomes = [round(0.5 + i * 1.0, 1) for i in range(15)]
    expected_cols = list(getattr(model, "feature_names_in_", RAW_FEATURE_COLUMNS))
    rows = []
    for inc in incomes:
        mod = dict(enriched_row, MedInc=inc)
        rows.append({col: float(mod[col]) for col in expected_cols})
    batch_df = pd.DataFrame(rows, columns=expected_cols)
    preds = model.predict(batch_df)
    return pd.DataFrame(
        {
            "Median Income ($10k)": incomes,
            "Predicted Price ($)": [round(max(float(p), 0.0) * 100_000.0, 0) for p in preds],
        }
    )


def render_hero_banner(active: bool, latency_ms: float | None, q_hash: str) -> None:
    """Render top valuation command banner."""
    if active and latency_ms is not None:
        pill = f"LIVE VALUATION · {latency_ms:.1f} MS · QUERY #{q_hash}"
        right_panel = (
            f'<div class="runtime-pill">'
            f'<div style="color:#67e8f9;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            f'<div>State: <span style="color:#10b981;">ACTIVE</span></div>'
            f'<div>Query Hash: <span style="color:#fff;">#{q_hash}</span></div>'
            f'<div>Latency: <span style="color:#fff;">{latency_ms:.2f} ms</span></div>'
            f'</div>'
        )
    else:
        pill = "STANDBY MODE · AWAITING PROPERTY PARAMETERS"
        right_panel = (
            '<div class="runtime-pill">'
            '<div style="color:#94a3b8;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            '<div>State: <span style="color:#f59e0b;">STANDBY</span></div>'
            '<div>Pipeline: <span style="color:#fff;">Tuned XGBoost</span></div>'
            '<div>Valuation: <span style="color:#64748b;">Not yet run</span></div>'
            '</div>'
        )

    st.markdown(
        f"""
<div class="hero-shell">
<div class="hero-flex">
<div>
<div class="live-pill"><span class="live-dot"></span>{pill}</div>
<h1 class="hero-title">California House Price Predictor</h1>
<p class="hero-sub">Real-time property valuation powered by Tuned XGBoost, engineered housing density ratios, and per-district TreeSHAP dollar attribution.</p>
</div>
{right_panel}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_standby_card() -> None:
    """Render standby radar card before first prediction runs."""
    st.markdown(
        """
<div class="standby-card">
<div class="radar-ring"><div class="radar-core"></div></div>
<div class="panel-kicker" style="margin-bottom:8px;">ZERO PRE-BAKED VALUATIONS · READY FOR QUERY</div>
<h2 style="font-family:'Space Grotesk',sans-serif;font-size:1.42rem;color:#f8fafc;margin:0 0 10px 0;">
Awaiting Property & Location Input
</h2>
<p style="color:#94a3b8;font-size:0.92rem;max-width:460px;margin:0 auto 16px auto;line-height:1.55;">
Configure the 8 California Housing features on the left and press <strong style="color:#67e8f9;">Predict House Price</strong>,
or select a market preset in the sidebar.
</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_valuation_card(
    pred_usd: float, bias_usd: float, enriched: dict
) -> None:
    """Render predicted USD price card alongside engineered ratio metrics."""
    if pred_usd >= 400_000:
        tier = "LUXURY / COASTAL TIER"
        color = "#00e5ff"
        bg = "rgba(0, 229, 255, 0.13)"
        border = "rgba(0, 229, 255, 0.45)"
    elif pred_usd >= 250_000:
        tier = "UPPER-MID MARKET"
        color = "#10b981"
        bg = "rgba(16, 185, 129, 0.13)"
        border = "rgba(16, 185, 129, 0.42)"
    elif pred_usd >= 150_000:
        tier = "MID-MARKET SUBURB"
        color = "#38bdf8"
        bg = "rgba(56, 189, 248, 0.13)"
        border = "rgba(56, 189, 248, 0.42)"
    else:
        tier = "VALUE / ENTRY MARKET"
        color = "#f59e0b"
        bg = "rgba(245, 158, 11, 0.13)"
        border = "rgba(245, 158, 11, 0.42)"

    delta_vs_base = pred_usd - bias_usd
    delta_sign = "+" if delta_vs_base >= 0 else "-"
    down_20 = pred_usd * 0.20

    html = f"""
<div class="val-card">
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
<span class="status-badge" style="background:{bg};border:1px solid {border};color:{color};">{tier}</span>
<span style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#94a3b8;">
CA Baseline: ${bias_usd:,.0f} ({delta_sign}${abs(delta_vs_base):,.0f})
</span>
</div>
<div class="price-hero">${pred_usd:,.0f}</div>
<div style="font-size:0.88rem;color:#94a3b8;">
Estimated median district value (1990 CA Census scale, capped at $500,000) · 20% Down Payment: <strong style="color:#e2e8f0;">${down_20:,.0f}</strong>
</div>
<div class="kpi-row">
<div class="kpi-box">
<div class="kpi-title">RoomsPerHousehold</div>
<div class="kpi-num" style="color:#67e8f9;">{enriched['RoomsPerHousehold']:.2f}</div>
<div class="kpi-sub">AveRooms / AveOccup</div>
</div>
<div class="kpi-box">
<div class="kpi-title">BedroomsRatio</div>
<div class="kpi-num" style="color:#34d399;">{enriched['BedroomsRatio']:.3f}</div>
<div class="kpi-sub">AveBedrms / AveRooms</div>
</div>
<div class="kpi-box">
<div class="kpi-title">PopulationPerHousehold</div>
<div class="kpi-num">{enriched['PopulationPerHousehold']:,.1f}</div>
<div class="kpi-sub">Population / AveOccup</div>
</div>
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def render_shap_bars(drivers: list[dict]) -> None:
    """Render exact dollar contribution bars for each feature."""
    max_abs = max((d["abs_usd"] for d in drivers), default=1.0) or 1.0
    items = []
    for d in drivers:
        width_pct = min(100.0, max(6.0, (d["abs_usd"] / max_abs) * 100.0))
        is_up = d["usd_delta"] >= 0
        bar_cls = "bar-fill-up" if is_up else "bar-fill-down"
        score_color = "#34d399" if is_up else "#fb7185"
        sign = "+" if is_up else "-"
        items.append(
            f'<div class="shap-item">'
            f'<div class="shap-meta">'
            f'<div><span class="shap-name">{d["feature"]}</span><span class="shap-val-tag">({d["value"]})</span></div>'
            f'<div class="shap-score" style="color:{score_color};">{sign}${abs(d["usd_delta"]):,.0f}</div>'
            f'</div>'
            f'<div class="bar-track"><div class="{bar_cls}" style="width:{width_pct:.1f}%;"></div></div>'
            f'</div>'
        )
    st.markdown('<div class="shap-list">' + "".join(items) + "</div>", unsafe_allow_html=True)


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
            f"Failed to load model pipeline: {exc}\n\n"
            "Ensure `scikit-learn==1.6.1` and `xgboost==2.1.4` are installed."
        )
        st.stop()

    with st.sidebar:
        st.markdown(
            '<div class="panel-kicker">MARKET PRESETS</div>'
            '<div style="font-size:0.84rem;color:#94a3b8;margin-bottom:10px;">Load a California real estate archetype to test immediately.</div>',
            unsafe_allow_html=True,
        )
        for preset_name in PRESET_PROFILES:
            is_active = st.session_state.get("active_preset") == preset_name
            icon = "🏙️" if "Los Angeles" in preset_name else "🌉"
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
        st.markdown('<div class="panel-kicker">ENGINE OPTIONS</div>', unsafe_allow_html=True)
        live_auto = st.checkbox(
            "Live Auto-Recalculate after query",
            key="live_auto_update",
        )
        st.caption(
            f"Model expects {getattr(model, 'n_features_in_', 8)} features · Ratios computed dynamically in app."
        )

    hero_slot = st.empty()
    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">PROPERTY & DISTRICT PARAMETERS (8 RAW FEATURES)</div>'
                '<div class="panel-heading">District Feature Controls</div>',
                unsafe_allow_html=True,
            )

            med_inc = st.slider(
                "MedInc — Median Income ($10k)",
                min_value=0.5,
                max_value=15.0,
                step=0.1,
                key="inp_MedInc",
            )
            house_age = st.slider(
                "HouseAge — Median House Age (Years)",
                min_value=1,
                max_value=52,
                step=1,
                key="inp_HouseAge",
            )

            c1, c2 = st.columns(2)
            with c1:
                ave_rooms = st.number_input(
                    "AveRooms — Avg Rooms / Household",
                    min_value=1.0,
                    max_value=50.0,
                    step=0.1,
                    key="inp_AveRooms",
                )
                population = st.number_input(
                    "Population — Block Population",
                    min_value=1,
                    max_value=40000,
                    step=50,
                    key="inp_Population",
                )
                latitude = st.number_input(
                    "Latitude",
                    min_value=32.5,
                    max_value=42.0,
                    step=0.05,
                    format="%.2f",
                    key="inp_Latitude",
                )
            with c2:
                ave_bedrms = st.number_input(
                    "AveBedrms — Avg Bedrooms / Household",
                    min_value=0.5,
                    max_value=20.0,
                    step=0.05,
                    key="inp_AveBedrms",
                )
                ave_occup = st.number_input(
                    "AveOccup — Avg Occupancy / Household",
                    min_value=0.5,
                    max_value=20.0,
                    step=0.1,
                    key="inp_AveOccup",
                )
                longitude = st.number_input(
                    "Longitude",
                    min_value=-124.3,
                    max_value=-114.3,
                    step=0.05,
                    format="%.2f",
                    key="inp_Longitude",
                )

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.button(
                "🏡 Predict House Price",
                key="btn_predict_now",
                type="primary",
                width="stretch",
                on_click=trigger_prediction,
            )

        raw_row = {
            "MedInc": float(med_inc),
            "HouseAge": int(house_age),
            "AveRooms": float(ave_rooms),
            "AveBedrms": float(ave_bedrms),
            "Population": int(population),
            "AveOccup": float(ave_occup),
            "Latitude": float(latitude),
            "Longitude": float(longitude),
        }
        enriched_row = compute_engineered_features(raw_row)
        cur_hash = profile_hash(raw_row)

        has_predicted = st.session_state.get("has_predicted", False)
        run_now = st.session_state.pop("run_now", False)

        if has_predicted and (live_auto or run_now or "last_result" not in st.session_state):
            t0 = perf_counter()
            input_df = build_model_input_df(model, enriched_row)
            raw_pred = max(float(model.predict(input_df)[0]), 0.0)
            pred_usd = raw_pred * 100_000.0
            drivers, bias_usd = compute_shap_drivers(model, input_df, enriched_row)
            income_df = compute_income_curve(model, enriched_row)
            latency_ms = (perf_counter() - t0) * 1000.0
            st.session_state["last_result"] = {
                "hash": cur_hash,
                "raw_row": raw_row,
                "enriched": enriched_row,
                "pred_usd": pred_usd,
                "bias_usd": bias_usd,
                "drivers": drivers,
                "income_df": income_df,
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

    with right_col:
        if last_res is not None:
            if is_stale:
                st.warning(
                    "Inputs updated while Live Auto-Recalculate is off — click **🏡 Predict House Price** to refresh valuation."
                )
            render_valuation_card(
                last_res["pred_usd"],
                last_res["bias_usd"],
                last_res["enriched"],
            )
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-kicker">REAL-TIME TREESHAP DOLLAR ATTRIBUTION</div>'
                    '<div class="panel-heading">Feature Price Drivers (USD Impact)</div>',
                    unsafe_allow_html=True,
                )
                render_shap_bars(last_res["drivers"])
        else:
            render_standby_card()

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        tab_geo, tab_curve, tab_bench = st.tabs(
            [
                "🗺️ California Geo-Location Map",
                "📈 Live Income Sensitivity Curve",
                "🏆 Model Benchmarking Suite",
            ]
        )

        with tab_geo:
            active_lat = last_res["raw_row"]["Latitude"] if last_res else float(latitude)
            active_lon = last_res["raw_row"]["Longitude"] if last_res else float(longitude)
            target_df = pd.DataFrame(
                [
                    {
                        "name": "Selected Property",
                        "lat": active_lat,
                        "lon": active_lon,
                    }
                ]
            )
            anchors_df = pd.DataFrame(CA_METRO_ANCHORS)
            deck = pdk.Deck(
                map_style=None,
                initial_view_state=pdk.ViewState(
                    latitude=active_lat,
                    longitude=active_lon,
                    zoom=5.6,
                    pitch=30,
                ),
                layers=[
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=anchors_df,
                        get_position="[lon, lat]",
                        get_color="[148, 163, 184, 150]",
                        get_radius=18000,
                        pickable=True,
                    ),
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=target_df,
                        get_position="[lon, lat]",
                        get_color="[0, 229, 255, 230]",
                        get_radius=26000,
                        pickable=True,
                    ),
                ],
                tooltip={"text": "{name}\nLat: {lat}, Lon: {lon}"},
            )
            st.pydeck_chart(deck, width="stretch")

        with tab_curve:
            if last_res is not None:
                st.caption(
                    f"Simulated property price across Median Income ($15k–$150k) at ({last_res['raw_row']['Latitude']:.2f}, {last_res['raw_row']['Longitude']:.2f})."
                )
                chart = (
                    alt.Chart(last_res["income_df"])
                    .mark_area(
                        line={"color": "#00e5ff", "strokeWidth": 3},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(0, 229, 255, 0.38)", offset=0),
                                alt.GradientStop(color="rgba(0, 229, 255, 0.02)", offset=1),
                            ],
                            x1=1,
                            x2=1,
                            y1=1,
                            y2=0,
                        ),
                    )
                    .encode(
                        x=alt.X("Median Income ($10k):Q", scale=alt.Scale(domain=[0.5, 14.5])),
                        y=alt.Y("Predicted Price ($):Q"),
                        tooltip=["Median Income ($10k)", alt.Tooltip("Predicted Price ($):Q", format="$,.0f")],
                    )
                    .properties(height=270)
                    .configure(background="transparent")
                    .configure_axis(
                        gridColor="rgba(148, 163, 184, 0.12)",
                        labelColor="#94a3b8",
                        titleColor="#cbd5e1",
                    )
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("Run a valuation or select a preset to generate the live Median Income price curve.")

        with tab_bench:
            rows_html = []
            for idx, (m_name, r2, rmse, note) in enumerate(MODEL_BENCHMARKS):
                cls = "bench-highlight" if idx == 0 else ""
                rows_html.append(
                    f'<tr class="{cls}"><td>{m_name}</td><td>{r2}</td><td>{rmse}</td><td>{note}</td></tr>'
                )
            st.markdown(
                '<table class="bench-table">'
                "<thead><tr><th>Model</th><th>R² Score</th><th>RMSE</th><th>Notes</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                '<div style="font-size:0.76rem;color:#64748b;margin-top:8px;">*Evaluated on held-out test set (4,128 California districts). Other rows reflect 5-Fold Cross-Validation means across 20,640 districts.</div>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
