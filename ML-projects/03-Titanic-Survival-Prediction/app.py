from hashlib import md5
from pathlib import Path
from time import perf_counter
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Intelligence | AI Command Center",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "titanic_survival_pipeline.pkl"
)

FEATURE_COLUMNS = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
    "FamilySize",
]

FEATURE_LABELS = {
    "pclass": "Passenger Class",
    "sex": "Gender",
    "age": "Age",
    "sibsp": "Siblings / Spouses",
    "parch": "Parents / Children",
    "fare": "Ticket Fare",
    "embarked": "Embarkation Port",
    "FamilySize": "Family Size",
}

PORT_NAMES = {
    "S": "Southampton",
    "C": "Cherbourg",
    "Q": "Queenstown",
}

CLASS_NAMES = {
    1: "1st Class (Upper)",
    2: "2nd Class (Middle)",
    3: "3rd Class (Lower)",
}

PASSENGER_PRESETS = {
    "1st Class Lady (Cherbourg)": {
        "pclass": 1,
        "sex": "female",
        "age": 36.0,
        "sibsp": 1,
        "parch": 0,
        "fare": 71.28,
        "embarked": "C",
    },
    "Borderline 3rd Class Female": {
        "pclass": 3,
        "sex": "female",
        "age": 26.0,
        "sibsp": 1,
        "parch": 0,
        "fare": 14.50,
        "embarked": "S",
    },
    "3rd Class Solo Male": {
        "pclass": 3,
        "sex": "male",
        "age": 25.0,
        "sibsp": 0,
        "parch": 0,
        "fare": 7.90,
        "embarked": "S",
    },
}

DEFAULT_FORM_VALUES = {
    "pclass": 3,
    "sex": "male",
    "age": 28.0,
    "sibsp": 0,
    "parch": 0,
    "fare": 14.45,
    "embarked": "S",
}

SAMPLE_MANIFEST = [
    {"Passenger": "Upper-Deck Aristocrat", "pclass": 1, "sex": "female", "age": 38.0, "sibsp": 1, "parch": 0, "fare": 71.28, "embarked": "C"},
    {"Passenger": "First-Class Businessman", "pclass": 1, "sex": "male", "age": 45.0, "sibsp": 0, "parch": 0, "fare": 52.00, "embarked": "S"},
    {"Passenger": "Second-Class Child", "pclass": 2, "sex": "male", "age": 8.0, "sibsp": 1, "parch": 1, "fare": 26.00, "embarked": "S"},
    {"Passenger": "Second-Class Solo Adult", "pclass": 2, "sex": "male", "age": 29.0, "sibsp": 0, "parch": 0, "fare": 13.00, "embarked": "S"},
    {"Passenger": "Third-Class Young Woman", "pclass": 3, "sex": "female", "age": 26.0, "sibsp": 1, "parch": 0, "fare": 14.50, "embarked": "S"},
    {"Passenger": "Steerage Solo Worker", "pclass": 3, "sex": "male", "age": 22.0, "sibsp": 0, "parch": 0, "fare": 7.25, "embarked": "S"},
]

MODEL_BENCHMARKS = [
    ("Tuned Random Forest (Deployed)", "0.8783 (CV) / 0.8430*", "81%*", "max_depth=5, min_samples_split=5, n_estimators=100 · Selected"),
    ("Tuned SVM (GridSearchCV)", "0.8606 (CV)", "—", "C=1, gamma=0.01, kernel='rbf'"),
    ("Random Forest (5-Fold CV)", "0.8672", "80.06%", "100 Estimators (Default)"),
    ("Logistic Regression (5-Fold CV)", "0.8525", "80.34%", "Baseline Linear (max_iter=1000)"),
    ("SVM (5-Fold CV)", "0.8475", "82.02%", "Default RBF Kernel"),
    ("Decision Tree (5-Fold CV)", "0.8429", "81.18%", "max_depth=5"),
    ("KNN (5-Fold CV)", "0.8364", "78.24%", "n_neighbors=7"),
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
    radial-gradient(circle at 88% 12%, rgba(59, 130, 246, 0.14), transparent 38%),
    radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.08), transparent 40%),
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
  padding: 8px 16px;
  color: var(--text-dim);
  font-weight: 600;
  font-size: 0.88rem;
}

.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(0, 229, 255, 0.2), rgba(59, 130, 246, 0.24)) !important;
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
  background: linear-gradient(135deg, #00c6ff 0%, #0284c7 50%, #10b981 100%) !important;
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
  background: linear-gradient(90deg, #ffffff 0%, #67e8f9 55%, #6ee7b7 100%);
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
  border-right-color: #10b981;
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

.family-banner {
  background: rgba(6, 9, 19, 0.62);
  border: 1px solid rgba(0, 229, 255, 0.22);
  border-radius: 12px;
  padding: 10px 14px;
  margin-top: 6px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.85rem;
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

.bar-fill-safe {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #10b981, #00e5ff);
  box-shadow: 0 0 12px rgba(0, 229, 255, 0.45);
}

.bar-fill-risk {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #fb7185, #ff3b5c);
  box-shadow: 0 0 12px rgba(255, 59, 92, 0.55);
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
    """Load and cache the trained Titanic survival Scikit-Learn pipeline."""
    return joblib.load(path)


def init_session_state() -> None:
    """Initialize passenger inputs in standby mode without pre-baked scores."""
    if "initialized" not in st.session_state:
        for key, val in DEFAULT_FORM_VALUES.items():
            st.session_state[f"inp_{key}"] = val
        st.session_state["has_predicted"] = False
        st.session_state["live_auto_update"] = True
        st.session_state["active_preset"] = None
        st.session_state["initialized"] = True


def apply_preset(preset_name: str) -> None:
    """Populate controls from a passenger archetype and trigger live prediction."""
    preset = PASSENGER_PRESETS[preset_name]
    for key, val in preset.items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["active_preset"] = preset_name
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True


def trigger_prediction() -> None:
    """Activate live prediction mode from the current manifest inputs."""
    st.session_state["active_preset"] = "Custom Passenger"
    st.session_state["has_predicted"] = True
    st.session_state["run_now"] = True


def reset_to_standby() -> None:
    """Reset inputs to defaults and return telemetry panel to standby mode."""
    for key, val in DEFAULT_FORM_VALUES.items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["active_preset"] = None
    st.session_state["has_predicted"] = False
    st.session_state["run_now"] = False
    st.session_state.pop("last_result", None)


def enrich_passenger_row(raw_row: dict) -> dict:
    """Compute FamilySize = sibsp + parch + 1 to match training preprocessing."""
    enriched = dict(raw_row)
    enriched["FamilySize"] = int(raw_row["sibsp"]) + int(raw_row["parch"]) + 1
    return enriched


def build_input_df(row: dict) -> pd.DataFrame:
    """Build a single-row DataFrame matching exact pipeline schema and dtypes."""
    enriched = enrich_passenger_row(row)
    df = pd.DataFrame([enriched], columns=FEATURE_COLUMNS)
    df["pclass"] = df["pclass"].astype("int64")
    df["age"] = df["age"].astype("float64")
    df["sibsp"] = df["sibsp"].astype("int64")
    df["parch"] = df["parch"].astype("int64")
    df["fare"] = df["fare"].astype("float64")
    df["FamilySize"] = df["FamilySize"].astype("int64")
    return df


def profile_hash(raw_row: dict, threshold: float) -> str:
    """Return a short deterministic fingerprint for the current passenger query."""
    payload = "|".join(f"{k}={raw_row[k]}" for k in FEATURE_COLUMNS) + f"|thr={threshold:.2f}"
    return md5(payload.encode("utf-8")).hexdigest()[:6].upper()


def compute_rf_path_contributions(
    model, input_df: pd.DataFrame, enriched_row: dict
) -> tuple[list[dict], float]:
    """Compute exact Saabas decision-path feature contributions averaged across all RF trees."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(input_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    encoded_names = list(preprocessor.get_feature_names_out())

    n_features = transformed.shape[1]
    bias_sum = 0.0
    contrib_sum = np.zeros(n_features, dtype=float)

    for est in classifier.estimators_:
        tree = est.tree_
        path = est.decision_path(transformed).indices
        node_vals = tree.value[path, 0]
        probs = node_vals[:, 1] / node_vals.sum(axis=1)
        bias_sum += float(probs[0])
        for pos in range(len(path) - 1):
            node_id = path[pos]
            feat_idx = int(tree.feature[node_id])
            if feat_idx >= 0:
                contrib_sum[feat_idx] += float(probs[pos + 1] - probs[pos])

    n_trees = max(len(classifier.estimators_), 1)
    baseline_prob = bias_sum / n_trees
    contribs = contrib_sum / n_trees

    grouped: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for enc_name, val in zip(encoded_names, contribs):
        raw_name = enc_name.split("__", 1)[1]
        matched_col = next(
            (c for c in FEATURE_COLUMNS if raw_name == c or raw_name.startswith(f"{c}_")),
            None,
        )
        if matched_col is not None:
            grouped[matched_col] += float(val)

    drivers = []
    for col, delta in grouped.items():
        raw_val = enriched_row[col]
        if col == "pclass":
            val_display = f"{raw_val} ({CLASS_NAMES[int(raw_val)].split(' ')[0]})"
        elif col == "sex":
            val_display = str(raw_val).capitalize()
        elif col == "embarked":
            val_display = PORT_NAMES.get(str(raw_val), str(raw_val))
        elif col == "fare":
            val_display = f"£{float(raw_val):,.2f}"
        elif col == "age":
            val_display = f"{float(raw_val):.1f} yrs"
        else:
            val_display = str(raw_val)

        drivers.append(
            {
                "feature": FEATURE_LABELS[col],
                "value": val_display,
                "delta": delta,
                "abs_delta": abs(delta),
            }
        )

    drivers.sort(key=lambda d: d["abs_delta"], reverse=True)
    return drivers, baseline_prob


def compute_what_if_scenarios(
    model, enriched_row: dict, base_prob: float, threshold: float
) -> list[dict]:
    """Evaluate concrete passenger attribute changes directly through the RF pipeline."""
    candidates = []

    if int(enriched_row["pclass"]) != 1:
        mod = dict(enriched_row, pclass=1, fare=max(float(enriched_row["fare"]), 75.0))
        candidates.append(
            ("1st Class Cabin Upgrade", "Move to upper deck (pclass=1, fare ≥ £75)", mod)
        )

    if int(enriched_row["pclass"]) == 3:
        mod = dict(enriched_row, pclass=2, fare=max(float(enriched_row["fare"]), 22.0))
        candidates.append(
            ("2nd Class Cabin Upgrade", "Move from steerage to middle cabin (pclass=2)", mod)
        )

    if float(enriched_row["age"]) > 14.0:
        mod = dict(enriched_row, age=8.0)
        candidates.append(
            ("Child Priority Cohort", "Simulated survival odds if aged 8 years", mod)
        )

    if enriched_row["embarked"] != "C":
        mod = dict(enriched_row, embarked="C")
        candidates.append(
            ("Cherbourg Embarkation", "Switch port of embarkation to Cherbourg (C)", mod)
        )

    if int(enriched_row["FamilySize"]) > 1:
        mod = dict(enriched_row, sibsp=0, parch=0)
        candidates.append(
            ("Solo Traveler", "Reset sibsp=0, parch=0 (FamilySize=1)", mod)
        )
    else:
        mod = dict(enriched_row, sibsp=1, parch=0)
        candidates.append(
            ("Travel With Companion", "Add 1 spouse/sibling (FamilySize=2)", mod)
        )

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
                "flips_safe": new_prob >= threshold and base_prob < threshold,
            }
        )

    results.sort(key=lambda r: r["delta_pts"], reverse=True)
    return results[:4]


def compute_age_class_trajectory(model, enriched_row: dict) -> pd.DataFrame:
    """Predict survival probabilities across Ages 1..80 for all 3 passenger classes."""
    ages = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    rows = []
    labels = []
    for pclass in [1, 2, 3]:
        for age_val in ages:
            row = enrich_passenger_row(dict(enriched_row, pclass=pclass, age=float(age_val)))
            rows.append(row)
            labels.append((CLASS_NAMES[pclass], age_val))

    batch_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    batch_df["pclass"] = batch_df["pclass"].astype("int64")
    batch_df["age"] = batch_df["age"].astype("float64")
    batch_df["sibsp"] = batch_df["sibsp"].astype("int64")
    batch_df["parch"] = batch_df["parch"].astype("int64")
    batch_df["fare"] = batch_df["fare"].astype("float64")
    batch_df["FamilySize"] = batch_df["FamilySize"].astype("int64")

    probs = model.predict_proba(batch_df)[:, 1]
    return pd.DataFrame(
        {
            "Age (Years)": [lbl[1] for lbl in labels],
            "Cabin Class": [lbl[0] for lbl in labels],
            "Survival Probability (%)": [round(float(p) * 100.0, 1) for p in probs],
        }
    )


def score_batch_dataframe(model, df_in: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Normalize raw Titanic columns, derive FamilySize if missing, and score all rows."""
    df = df_in.copy()
    df.columns = [c.strip() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    required_base = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    missing = [c for c in required_base if c not in col_map]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    work = pd.DataFrame(
        {
            "pclass": pd.to_numeric(df[col_map["pclass"]], errors="coerce").fillna(3).astype("int64"),
            "sex": df[col_map["sex"]].astype(str).str.strip().str.lower(),
            "age": pd.to_numeric(df[col_map["age"]], errors="coerce"),
            "sibsp": pd.to_numeric(df[col_map["sibsp"]], errors="coerce").fillna(0).astype("int64"),
            "parch": pd.to_numeric(df[col_map["parch"]], errors="coerce").fillna(0).astype("int64"),
            "fare": pd.to_numeric(df[col_map["fare"]], errors="coerce"),
            "embarked": df[col_map["embarked"]].astype(str).str.strip().str.upper().str[:1],
        }
    )
    if "familysize" in col_map:
        work["FamilySize"] = pd.to_numeric(df[col_map["familysize"]], errors="coerce").fillna(
            work["sibsp"] + work["parch"] + 1
        ).astype("int64")
    else:
        work["FamilySize"] = (work["sibsp"] + work["parch"] + 1).astype("int64")

    work = work[FEATURE_COLUMNS]
    probs = model.predict_proba(work)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = df.copy()
    out["FamilySize"] = work["FamilySize"]
    out["Survival_Prob (%)"] = np.round(probs * 100.0, 1)
    out["Prediction"] = np.where(preds == 1, "Survived (1)", "Did Not Survive (0)")
    return out


def render_hero_banner(active: bool, latency_ms: float | None, q_hash: str) -> None:
    """Render top Titanic intelligence command banner."""
    if active and latency_ms is not None:
        status_pill = f"LIVE INFERENCE · {latency_ms:.1f} MS · MANIFEST #{q_hash}"
        right_panel = (
            f'<div class="runtime-pill">'
            f'<div style="color:#67e8f9;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            f'<div>State: <span style="color:#10b981;">ACTIVE</span></div>'
            f'<div>Query Hash: <span style="color:#fff;">#{q_hash}</span></div>'
            f'<div>Latency: <span style="color:#fff;">{latency_ms:.2f} ms</span></div>'
            f'</div>'
        )
    else:
        status_pill = "STANDBY MODE · AWAITING PASSENGER MANIFEST"
        right_panel = (
            '<div class="runtime-pill">'
            '<div style="color:#94a3b8;font-weight:700;margin-bottom:4px;">ENGINE TELEMETRY</div>'
            '<div>State: <span style="color:#f59e0b;">STANDBY</span></div>'
            '<div>Model: <span style="color:#fff;">Tuned Random Forest</span></div>'
            '<div>Score: <span style="color:#64748b;">Not yet run</span></div>'
            '</div>'
        )

    st.markdown(
        f"""
<div class="hero-shell">
<div class="hero-flex">
<div>
<div class="live-pill"><span class="live-dot"></span>{status_pill}</div>
<h1 class="hero-title">Titanic Survival Intelligence</h1>
<p class="hero-sub">Configure any passenger profile or test a historical archetype to run Tuned Random Forest scoring, exact tree-path attributions, and live survival counterfactuals.</p>
</div>
{right_panel}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_standby_card() -> None:
    """Render clean standby radar panel before the first query executes."""
    st.markdown(
        """
<div class="standby-card">
<div class="radar-ring"><div class="radar-core"></div></div>
<div class="panel-kicker" style="margin-bottom:8px;">ZERO PRE-BAKED SCORES · READY FOR QUERY</div>
<h2 style="font-family:'Space Grotesk',sans-serif;font-size:1.45rem;color:#f8fafc;margin:0 0 10px 0;">
Awaiting Passenger Manifest Query
</h2>
<p style="color:#94a3b8;font-size:0.93rem;max-width:460px;margin:0 auto 16px auto;line-height:1.55;">
Set the passenger parameters on the left and press <strong style="color:#67e8f9;">Analyze Survival Odds</strong>,
or select a passenger archetype in the sidebar to run real-time inference.
</p>
<div style="display:inline-flex;gap:10px;flex-wrap:wrap;justify-content:center;">
<span class="profile-tag">Live Survival Gauge</span>
<span class="profile-tag">Exact RF Path Attribution</span>
<span class="profile-tag">Cabin Upgrade Simulator</span>
<span class="profile-tag">Batch Manifest Scoring</span>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_gauge_card(
    prob: float, baseline_prob: float, threshold: float, enriched: dict
) -> None:
    """Render animated SVG survival gauge + passenger manifest KPIs."""
    pct = prob * 100.0
    pred = 1 if prob >= threshold else 0
    arc_len = 377.0
    dash_offset = arc_len * (1.0 - min(max(prob, 0.0), 1.0))

    if pred == 1:
        accent = "#10b981"
        glow = "rgba(16, 185, 129, 0.5)"
        badge_bg = "rgba(16, 185, 129, 0.14)"
        badge_border = "rgba(16, 185, 129, 0.45)"
        badge_text = "LIKELY SURVIVED · CLASS 1"
    elif prob >= 0.35:
        accent = "#f59e0b"
        glow = "rgba(245, 158, 11, 0.45)"
        badge_bg = "rgba(245, 158, 11, 0.14)"
        badge_border = "rgba(245, 158, 11, 0.42)"
        badge_text = "BORDERLINE · UNCERTAIN"
    else:
        accent = "#ff3b5c"
        glow = "rgba(255, 59, 92, 0.55)"
        badge_bg = "rgba(255, 59, 92, 0.14)"
        badge_border = "rgba(255, 59, 92, 0.45)"
        badge_text = "HIGH FATALITY RISK · CLASS 0"

    fam_size = int(enriched["FamilySize"])
    fam_tier = "Solo" if fam_size == 1 else ("Small (2–4)" if fam_size <= 4 else "Large (5+)")
    delta_pts = (prob - baseline_prob) * 100.0
    port_label = PORT_NAMES.get(str(enriched["embarked"]), str(enriched["embarked"]))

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
<text x="140" y="138" text-anchor="middle" fill="#94a3b8" font-family="Inter, sans-serif" font-size="11" letter-spacing="1.6" font-weight="600">SURVIVAL PROBABILITY</text>
</svg>
</div>
<div>
<div class="status-badge" style="background:{badge_bg};border:1px solid {badge_border};color:{accent};">{badge_text}</div>
<div style="font-size:0.9rem;color:#cbd5e1;line-height:1.45;">
Live model output: <strong style="color:#fff;">{'Survived (1)' if pred == 1 else 'Did Not Survive (0)'}</strong> at
<strong style="color:#fff;">{threshold*100:.0f}%</strong> cutoff · Fatality risk <strong style="color:#fff;">{(1.0-prob)*100:.1f}%</strong>.
</div>
<div class="profile-tags">
<span class="profile-tag">{CLASS_NAMES[int(enriched['pclass'])]}</span>
<span class="profile-tag">{str(enriched['sex']).capitalize()}</span>
<span class="profile-tag">{float(enriched['age']):.1f} yrs</span>
<span class="profile-tag">£{float(enriched['fare']):,.2f}</span>
<span class="profile-tag">{port_label}</span>
</div>
<div class="kpi-row">
<div class="kpi-box">
<div class="kpi-title">Forest Baseline</div>
<div class="kpi-num">{baseline_prob*100:.1f}%</div>
</div>
<div class="kpi-box">
<div class="kpi-title">Delta vs Base</div>
<div class="kpi-num" style="color:{accent};">{delta_pts:+.1f} pts</div>
</div>
<div class="kpi-box">
<div class="kpi-title">Family Group</div>
<div class="kpi-num" style="font-size:0.95rem;padding-top:3px;">{fam_size} · {fam_tier}</div>
</div>
</div>
</div>
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def render_path_bars(drivers: list[dict]) -> None:
    """Render exact Random Forest decision-path contribution bars."""
    max_abs = max((d["abs_delta"] for d in drivers), default=0.01) or 0.01
    items_html = []
    for d in drivers:
        width_pct = min(100.0, max(6.0, (d["abs_delta"] / max_abs) * 100.0))
        is_safe = d["delta"] >= 0
        bar_cls = "bar-fill-safe" if is_safe else "bar-fill-risk"
        score_color = "#34d399" if is_safe else "#ff5c7a"
        pts = d["delta"] * 100.0
        direction = "lifts survival" if is_safe else "lowers survival"
        items_html.append(
            f'<div class="shap-item">'
            f'<div class="shap-meta">'
            f'<div><span class="shap-name">{d["feature"]}</span><span class="shap-val-tag">({d["value"]})</span></div>'
            f'<div class="shap-score" style="color:{score_color};">{pts:+.1f} pts · {direction}</div>'
            f'</div>'
            f'<div class="bar-track"><div class="{bar_cls}" style="width:{width_pct:.1f}%;"></div></div>'
            f'</div>'
        )
    st.markdown(
        '<div class="shap-list">' + "".join(items_html) + "</div>",
        unsafe_allow_html=True,
    )


def render_what_if_cards(scenarios: list[dict]) -> None:
    """Render live counterfactual cabin/demographic simulation cards."""
    cards = []
    for sc in scenarios:
        delta = sc["delta_pts"]
        delta_color = "#10b981" if delta > 0 else "#f59e0b"
        badge = (
            '<span style="color:#00e5ff;font-size:0.7rem;font-weight:700;">FLIPS TO SURVIVED ✓</span>'
            if sc["flips_safe"]
            else '<span style="color:#94a3b8;font-size:0.7rem;">SURVIVAL SHIFT</span>'
        )
        cards.append(
            f'<div class="whatif-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
            f'<span class="whatif-title">{sc["title"]}</span>{badge}'
            f'</div>'
            f'<div class="whatif-sub">{sc["desc"]}</div>'
            f'<div class="whatif-nums">'
            f'<span style="color:#f8fafc;font-size:1.05rem;font-weight:700;">{sc["new_prob"]*100:.1f}% survival</span>'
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
            f"Failed to load Titanic model pipeline: {exc}\n\n"
            "Ensure `scikit-learn==1.6.1` is installed (`pip install -r requirements.txt`)."
        )
        st.stop()

    with st.sidebar:
        st.markdown(
            '<div class="panel-kicker">PASSENGER ARCHETYPES</div>'
            '<div style="font-size:0.84rem;color:#94a3b8;margin-bottom:10px;">Load & score a passenger profile in one click, or customize inputs on the left.</div>',
            unsafe_allow_html=True,
        )
        for preset_name in PASSENGER_PRESETS:
            is_active = st.session_state.get("active_preset") == preset_name
            icon = "👑" if "1st Class" in preset_name else ("⚡" if "Borderline" in preset_name else "⚓")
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
        st.markdown('<div class="panel-kicker">ENGINE SETTINGS</div>', unsafe_allow_html=True)
        live_auto = st.checkbox(
            "Live Auto-Recalculate after query",
            key="live_auto_update",
            help="Once an analysis runs, changing any passenger control updates survival scores immediately.",
        )
        threshold_pct = st.slider(
            "Classification Threshold (%)",
            min_value=15,
            max_value=85,
            value=50,
            step=5,
            help="Default Scikit-Learn decision boundary is 50%.",
        )
        threshold = threshold_pct / 100.0
        st.caption("Pipeline: SimpleImputer → Scaler / OHE → Tuned Random Forest (100 trees)")

    hero_slot = st.empty()
    left_col, right_col = st.columns([1.02, 1.18], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">PASSENGER MANIFEST (7 INPUTS + ENGINEERED FAMILY SIZE)</div>'
                '<div class="panel-heading">Passenger Profile Controls</div>',
                unsafe_allow_html=True,
            )

            tab_ticket, tab_demo = st.tabs(["🎫 Ticket & Voyage", "👤 Demographics & Family"])

            with tab_ticket:
                pclass = st.selectbox(
                    "Passenger Class (pclass)",
                    options=[1, 2, 3],
                    format_func=lambda x: CLASS_NAMES[x],
                    key="inp_pclass",
                )
                c1, c2 = st.columns(2)
                with c1:
                    fare = st.number_input(
                        "Ticket Fare (£)",
                        min_value=0.0,
                        max_value=550.0,
                        step=0.5,
                        key="inp_fare",
                    )
                with c2:
                    embarked = st.selectbox(
                        "Embarkation Port",
                        options=["S", "C", "Q"],
                        format_func=lambda p: f"{p} — {PORT_NAMES[p]}",
                        key="inp_embarked",
                    )

            with tab_demo:
                d1, d2 = st.columns(2)
                with d1:
                    sex = st.selectbox(
                        "Gender (sex)",
                        options=["female", "male"],
                        format_func=lambda s: s.capitalize(),
                        key="inp_sex",
                    )
                with d2:
                    age = st.slider(
                        "Age (Years)",
                        min_value=0.5,
                        max_value=80.0,
                        step=0.5,
                        key="inp_age",
                    )

                f1, f2 = st.columns(2)
                with f1:
                    sibsp = st.number_input(
                        "Siblings / Spouses (sibsp)",
                        min_value=0,
                        max_value=8,
                        step=1,
                        key="inp_sibsp",
                    )
                with f2:
                    parch = st.number_input(
                        "Parents / Children (parch)",
                        min_value=0,
                        max_value=6,
                        step=1,
                        key="inp_parch",
                    )

                family_size_live = int(sibsp) + int(parch) + 1
                st.markdown(
                    f'<div class="family-banner">'
                    f'<span style="color:#94a3b8;">Engineered Feature: <strong style="color:#e2e8f0;">FamilySize</strong> (sibsp + parch + 1)</span>'
                    f'<span style="font-family:JetBrains Mono,monospace;color:#67e8f9;font-weight:700;">{family_size_live}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            st.button(
                "🚢 Analyze Survival Odds",
                key="btn_predict_now",
                type="primary",
                width="stretch",
                on_click=trigger_prediction,
            )

        raw_row = {
            "pclass": int(pclass),
            "sex": str(sex),
            "age": float(age),
            "sibsp": int(sibsp),
            "parch": int(parch),
            "fare": float(fare),
            "embarked": str(embarked),
        }
        enriched_row = enrich_passenger_row(raw_row)
        cur_hash = profile_hash(enriched_row, threshold)

        has_predicted = st.session_state.get("has_predicted", False)
        run_now = st.session_state.pop("run_now", False)

        if has_predicted and (live_auto or run_now or "last_result" not in st.session_state):
            t0 = perf_counter()
            input_df = build_input_df(enriched_row)
            surv_prob = float(model.predict_proba(input_df)[0][1])
            drivers, baseline_prob = compute_rf_path_contributions(model, input_df, enriched_row)
            scenarios = compute_what_if_scenarios(model, enriched_row, surv_prob, threshold)
            traj_df = compute_age_class_trajectory(model, enriched_row)
            latency_ms = (perf_counter() - t0) * 1000.0
            st.session_state["last_result"] = {
                "hash": cur_hash,
                "enriched": enriched_row,
                "threshold": threshold,
                "surv_prob": surv_prob,
                "baseline_prob": baseline_prob,
                "drivers": drivers,
                "scenarios": scenarios,
                "traj_df": traj_df,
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
                "Manifest updated while Live Auto-Recalculate is off — click **🚢 Analyze Survival Odds** to refresh scores."
            )
        with left_col:
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-kicker">COUNTERFACTUAL SIMULATOR</div>'
                    '<div class="panel-heading">What-If Survival Interventions</div>',
                    unsafe_allow_html=True,
                )
                render_what_if_cards(last_res["scenarios"])

        with right_col:
            render_gauge_card(
                last_res["surv_prob"],
                last_res["baseline_prob"],
                last_res["threshold"],
                last_res["enriched"],
            )
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-kicker">EXACT RANDOM FOREST TREE-PATH ATTRIBUTION</div>'
                    '<div class="panel-heading">Feature Survival Drivers (Percentage Points)</div>',
                    unsafe_allow_html=True,
                )
                render_path_bars(last_res["drivers"])
    else:
        with right_col:
            render_standby_card()

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        tab_curve, tab_batch, tab_bench = st.tabs(
            [
                "📈 Age × Class Survival Curve",
                "📋 Batch Manifest Scoring",
                "🏆 Model Benchmarking Suite",
            ]
        )

        with tab_curve:
            if last_res is not None:
                st.caption(
                    f"Simulated survival probability across Ages 1–80 for manifest #{last_res['hash']} across all 3 passenger classes."
                )
                chart = (
                    alt.Chart(last_res["traj_df"])
                    .mark_line(point=True, strokeWidth=3)
                    .encode(
                        x=alt.X("Age (Years):Q", scale=alt.Scale(domain=[0, 80])),
                        y=alt.Y("Survival Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color(
                            "Cabin Class:N",
                            scale=alt.Scale(
                                domain=[CLASS_NAMES[1], CLASS_NAMES[2], CLASS_NAMES[3]],
                                range=["#10b981", "#00e5ff", "#ff3b5c"],
                            ),
                        ),
                        tooltip=["Cabin Class", "Age (Years)", "Survival Probability (%)"],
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
                st.info("Run a prediction or select a passenger archetype to generate the live Age × Cabin Class survival curve.")

        with tab_batch:
            st.caption(
                "Score multiple passengers at once by running the built-in manifest or uploading a CSV (`pclass, sex, age, sibsp, parch, fare, embarked`)."
            )
            b1, b2 = st.columns([1, 2])
            with b1:
                run_sample_batch = st.button("⚡ Score Sample Manifest (6 Passengers)", width="stretch")
            with b2:
                uploaded_csv = st.file_uploader("Or upload Titanic CSV", type=["csv"], label_visibility="collapsed")

            batch_source = None
            if uploaded_csv is not None:
                try:
                    batch_source = pd.read_csv(uploaded_csv)
                except Exception as exc:
                    st.error(f"Could not read CSV file: {exc}")
            elif run_sample_batch:
                batch_source = pd.DataFrame(SAMPLE_MANIFEST)

            if batch_source is not None:
                try:
                    scored_df = score_batch_dataframe(model, batch_source, threshold)
                    st.dataframe(scored_df, width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Download Scored Manifest CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="titanic_scored_manifest.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Batch scoring failed: {exc}")

        with tab_bench:
            rows_html = []
            for idx, (m_name, auc_val, acc_val, note) in enumerate(MODEL_BENCHMARKS):
                cls = "bench-highlight" if idx == 0 else ""
                rows_html.append(
                    f'<tr class="{cls}"><td>{m_name}</td><td>{auc_val}</td><td>{acc_val}</td><td>{note}</td></tr>'
                )
            st.markdown(
                '<table class="bench-table">'
                "<thead><tr><th>Model</th><th>ROC-AUC</th><th>Accuracy</th><th>Notes</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                '<div style="font-size:0.76rem;color:#64748b;margin-top:8px;">*Evaluated on held-out test set (179 passengers: Class 1 Precision 0.86, Recall 0.61, F1 0.71). Other rows reflect 5-Fold Stratified Cross-Validation means across 712 training records.</div>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
