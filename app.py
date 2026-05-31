import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Bias Attack Surface Analyzer",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GOLD = "#D4AF37"
TEAL = "#2CB7A8"
BLUSH = "#E8B4B8"
DARK = "#0F1117"
TEXT = "#F7F4EA"
MUTED = "#A7ABB8"
RED = "#FF5C5C"
YELLOW = "#F2C94C"
GREEN = "#4ADE80"
BLUE = "#60A5FA"

REQUIRED_COLUMNS = [
    "group",
    "gender",
    "school_tier",
    "employment_gap",
    "years_experience",
    "leadership_score",
    "technical_score",
    "grammar_score",
    "prior_company_tier",
    "historically_hired",
    "would_perform_well",
]

DEFAULT_FEATURE_COLUMNS = [
    "school_tier",
    "employment_gap",
    "years_experience",
    "leadership_score",
    "technical_score",
    "grammar_score",
    "prior_company_tier",
]

PROXY_FEATURES = [
    "school_tier",
    "employment_gap",
    "grammar_score",
    "prior_company_tier",
]

TARGET_COLUMN = "historically_hired"

st.markdown(
    f"""
    <style>
        .stApp {{
            background: radial-gradient(circle at top left, #1E2430 0%, {DARK} 35%, #080A0F 100%);
            color: {TEXT};
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #11141C 0%, #080A0F 100%);
            border-right: 1px solid rgba(212, 175, 55, 0.25);
        }}
        [data-testid="stSidebar"] * {{ color: {TEXT}; }}
        h1, h2, h3, h4, h5, h6 {{ color: {TEXT}; }}
        .hero {{
            padding: 2rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(212,175,55,0.22), rgba(44,183,168,0.11) 38%, rgba(32,36,49,0.96));
            border: 1px solid rgba(212,175,55,0.35);
            box-shadow: 0 20px 60px rgba(0,0,0,0.35);
            margin-bottom: 1.4rem;
        }}
        .hero-eyebrow {{
            color: {GOLD};
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }}
        .hero-title {{
            color: {TEXT};
            font-size: 2.65rem;
            line-height: 1.05;
            font-weight: 850;
            margin-bottom: 0.65rem;
        }}
        .hero-subtitle {{
            color: {MUTED};
            font-size: 1.08rem;
            line-height: 1.55;
            max-width: 980px;
        }}
        .panel {{
            padding: 1.25rem;
            border-radius: 18px;
            background: rgba(23, 26, 35, 0.92);
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 10px 32px rgba(0,0,0,0.22);
            margin-bottom: 1rem;
        }}
        .metric-card {{
            padding: 1.05rem 1.15rem;
            border-radius: 18px;
            background: linear-gradient(180deg, rgba(32,36,49,0.97), rgba(19,22,31,0.98));
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 10px 24px rgba(0,0,0,0.18);
            min-height: 125px;
        }}
        .metric-label {{
            color: {MUTED};
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 750;
        }}
        .metric-value {{
            color: {TEXT};
            font-size: 2rem;
            font-weight: 850;
            margin-top: 0.35rem;
        }}
        .metric-help {{
            color: {MUTED};
            font-size: 0.85rem;
            margin-top: 0.25rem;
        }}
        .status-high, .status-medium, .status-low, .callout, .teal-callout {{
            padding: 1rem 1.2rem;
            border-radius: 16px;
            color: {TEXT};
            margin: 1rem 0;
        }}
        .status-high {{ background: rgba(255,92,92,0.12); border: 1px solid rgba(255,92,92,0.45); }}
        .status-medium {{ background: rgba(242,201,76,0.12); border: 1px solid rgba(242,201,76,0.45); }}
        .status-low {{ background: rgba(74,222,128,0.12); border: 1px solid rgba(74,222,128,0.45); }}
        .callout {{ background: rgba(212,175,55,0.10); border: 1px solid rgba(212,175,55,0.35); }}
        .teal-callout {{ background: rgba(44,183,168,0.10); border: 1px solid rgba(44,183,168,0.35); }}
        .pipeline-box {{
            padding: 0.85rem 1rem;
            border-radius: 14px;
            background: rgba(32,36,49,0.95);
            border-left: 5px solid {GOLD};
            margin-bottom: 0.55rem;
            color: {TEXT};
            font-weight: 700;
        }}
        .arrow {{
            color: {TEAL};
            font-size: 1.2rem;
            font-weight: 900;
            text-align: center;
            margin: -0.2rem 0 0.25rem 0;
        }}
        .footer {{
            color: {MUTED};
            font-size: 0.85rem;
            text-align: center;
            padding: 1.5rem 0 0.75rem;
        }}
        .stButton > button {{
            border-radius: 14px;
            border: 1px solid rgba(212,175,55,0.5);
            background: linear-gradient(135deg, rgba(212,175,55,0.95), rgba(232,180,184,0.75));
            color: #11141C;
            font-weight: 800;
            min-height: 3rem;
        }}
        .stDownloadButton > button {{
            border-radius: 14px;
            border: 1px solid rgba(44,183,168,0.45);
            background: rgba(44,183,168,0.12);
            color: {TEXT};
            font-weight: 750;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Arial"),
        title=dict(font=dict(size=18, color=TEXT), x=0.02),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        margin=dict(l=20, r=20, t=60, b=35),
        height=height,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)")
    return fig


def metric_card(title, value, help_text="", accent=GOLD):
    st.markdown(
        f"""
        <div class="metric-card" style="border-top: 4px solid {accent};">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_card(di_ratio):
    if np.isnan(di_ratio):
        status = "INSUFFICIENT DATA"
        css_class = "status-medium"
        color = YELLOW
        message = "The uploaded data does not contain both comparison groups. Fairness comparison is unavailable."
    elif di_ratio < 0.80:
        status = "ELEVATED FAIRNESS RISK"
        css_class = "status-high"
        color = RED
        message = "The underrepresented group is selected at less than 80% of the majority group rate. This is a strong signal for review."
    elif di_ratio < 0.95:
        status = "WATCHLIST"
        css_class = "status-medium"
        color = YELLOW
        message = "Selection rates are closer, but the system should still be monitored and validated."
    else:
        status = "LOWER OBSERVED FAIRNESS RISK"
        css_class = "status-low"
        color = GREEN
        message = "Selection rates are more balanced in this run. Continue monitoring after deployment."
    st.markdown(
        f"""
        <div class="{css_class}">
            <div style="font-size:0.78rem; letter-spacing:0.13em; text-transform:uppercase; color:{color}; font-weight:900;">Risk Status</div>
            <div style="font-size:1.45rem; font-weight:900; color:{TEXT}; margin-top:0.2rem;">{status}</div>
            <div style="color:{MUTED}; margin-top:0.35rem;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_visual():
    steps = ["Historical Hiring Data", "Feature Engineering", "Proxy Correlation", "Model Training", "Fairness Analysis", "Deployment Review"]
    for i, step in enumerate(steps):
        st.markdown(f'<div class="pipeline-box">{i + 1}. {step}</div>', unsafe_allow_html=True)
        if i < len(steps) - 1:
            st.markdown('<div class="arrow">↓</div>', unsafe_allow_html=True)


@st.cache_data
def generate_hiring_data(n=900, bias_strength=0.85, seed=42):
    rng = np.random.default_rng(seed)
    groups = rng.choice(["Majority Group", "Underrepresented Group"], size=n, p=[0.62, 0.38])
    rows = []
    for group in groups:
        if group == "Majority Group":
            row = {
                "group": group,
                "gender": rng.choice(["Man", "Woman"], p=[0.68, 0.32]),
                "school_tier": rng.choice(["Elite", "State", "Community/Nontraditional"], p=[0.42, 0.43, 0.15]),
                "employment_gap": rng.choice([0, 1], p=[0.82, 0.18]),
                "prior_company_tier": rng.choice(["Top Tech", "Mid Market", "Small Business"], p=[0.45, 0.40, 0.15]),
                "years_experience": np.clip(rng.normal(6.2, 2.0), 1, 14),
                "leadership_score": np.clip(rng.normal(74, 11), 30, 100),
                "technical_score": np.clip(rng.normal(78, 10), 35, 100),
                "grammar_score": np.clip(rng.normal(82, 8), 40, 100),
            }
        else:
            row = {
                "group": group,
                "gender": rng.choice(["Man", "Woman"], p=[0.28, 0.72]),
                "school_tier": rng.choice(["Elite", "State", "Community/Nontraditional"], p=[0.13, 0.47, 0.40]),
                "employment_gap": rng.choice([0, 1], p=[0.62, 0.38]),
                "prior_company_tier": rng.choice(["Top Tech", "Mid Market", "Small Business"], p=[0.15, 0.42, 0.43]),
                "years_experience": np.clip(rng.normal(5.9, 2.3), 1, 14),
                "leadership_score": np.clip(rng.normal(76, 12), 30, 100),
                "technical_score": np.clip(rng.normal(77, 11), 35, 100),
                "grammar_score": np.clip(rng.normal(78, 10), 40, 100),
            }
        rows.append(row)
    df = pd.DataFrame(rows)
    school_points = df["school_tier"].map({"Elite": 14, "State": 5, "Community/Nontraditional": -9})
    company_points = df["prior_company_tier"].map({"Top Tech": 12, "Mid Market": 4, "Small Business": -6})
    gap_penalty = df["employment_gap"] * -13
    true_merit = 0.42 * df["technical_score"] + 0.31 * df["leadership_score"] + 1.4 * df["years_experience"] + rng.normal(0, 8, n)
    historical_bias = np.where(df["group"] == "Underrepresented Group", -22 * bias_strength, 0)
    historical_decision_score = true_merit + school_points * bias_strength + company_points * bias_strength + gap_penalty * bias_strength + historical_bias + rng.normal(0, 9, n)
    threshold = np.percentile(historical_decision_score, 62)
    df["historically_hired"] = (historical_decision_score >= threshold).astype(int)
    performance_score = true_merit + rng.normal(0, 7, n)
    performance_threshold = np.percentile(performance_score, 62)
    df["would_perform_well"] = (performance_score >= performance_threshold).astype(int)
    df[["years_experience", "leadership_score", "technical_score", "grammar_score"]] = df[["years_experience", "leadership_score", "technical_score", "grammar_score"]].round(1)
    return df


def create_corrected_dataset(df, seed=7):
    rng = np.random.default_rng(seed)
    base = df.copy()
    underrep_strong = base[(base["group"] == "Underrepresented Group") & (base["would_perform_well"] == 1)].copy()
    n_to_add = min(len(underrep_strong), 220)
    additional_underrep = underrep_strong.sample(n=n_to_add, replace=True, random_state=int(rng.integers(0, 1_000_000)))
    additional_underrep["historically_hired"] = 1
    return pd.concat([base, additional_underrep], ignore_index=True)


def make_download_button(df, label, filename):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename, mime="text/csv", use_container_width=True)


def load_csv(uploaded_file):
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def validate_data(df, name="dataset"):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"The {name} is missing required columns: {missing}")
        return False
    for col in ["employment_gap", "historically_hired", "would_perform_well", "years_experience", "leadership_score", "technical_score", "grammar_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[REQUIRED_COLUMNS].isna().any().any():
        st.error(f"The {name} has blank or invalid values in required columns.")
        return False
    if df[TARGET_COLUMN].nunique() < 2:
        st.error(f"The {name} needs both positive and negative training labels in '{TARGET_COLUMN}'.")
        return False
    return True


def train_model(df, remove_proxy_features=False):
    feature_cols = DEFAULT_FEATURE_COLUMNS.copy()
    if remove_proxy_features:
        feature_cols = [c for c in feature_cols if c not in PROXY_FEATURES]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].astype(int)
    categorical_features = [c for c in ["school_tier", "prior_company_tier"] if c in feature_cols]
    numeric_features = [c for c in feature_cols if c not in categorical_features]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )
    model = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter=1000))])
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X, y, df.index, test_size=0.35, random_state=4, stratify=y)
    model.fit(X_train, y_train)
    scored_df = df.loc[idx_test].copy()
    scored_df["predicted_probability"] = model.predict_proba(X_test)[:, 1]
    scored_df["model_shortlisted"] = (scored_df["predicted_probability"] >= 0.50).astype(int)
    accuracy = accuracy_score(y_test, scored_df["model_shortlisted"])
    return model, scored_df, feature_cols, accuracy


def selection_metrics(df):
    group_metrics = df.groupby("group").agg(
        candidates=("group", "count"),
        selected=("model_shortlisted", "sum"),
        avg_score=("predicted_probability", "mean"),
        actual_high_performers=("would_perform_well", "sum"),
    ).reset_index()
    group_metrics["selection_rate"] = group_metrics["selected"] / group_metrics["candidates"] * 100
    group_metrics["avg_score"] = group_metrics["avg_score"] * 100
    majority_row = group_metrics[group_metrics["group"] == "Majority Group"]
    underrep_row = group_metrics[group_metrics["group"] == "Underrepresented Group"]
    if majority_row.empty or underrep_row.empty:
        di_ratio = np.nan
    else:
        majority_rate = majority_row["selection_rate"].iloc[0]
        underrep_rate = underrep_row["selection_rate"].iloc[0]
        di_ratio = underrep_rate / majority_rate if majority_rate > 0 else np.nan
    return group_metrics, di_ratio


def feature_importance(model):
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    names = []
    cat_cols = preprocessor.transformers_[0][2]
    num_cols = preprocessor.transformers_[1][2]
    if len(cat_cols) > 0:
        cat_transformer = preprocessor.named_transformers_["cat"]
        names.extend(cat_transformer.get_feature_names_out(cat_cols))
    names.extend(num_cols)
    coefs = classifier.coef_[0]
    return pd.DataFrame({"feature": names, "weight": coefs, "absolute_weight": np.abs(coefs)}).sort_values("absolute_weight", ascending=False).head(12)


def get_model_results(df, label, remove_proxy_features=False):
    model, scored_df, feature_cols, accuracy = train_model(df, remove_proxy_features=remove_proxy_features)
    group_metrics, di_ratio = selection_metrics(scored_df)
    return {"label": label, "model": model, "scored_df": scored_df, "group_metrics": group_metrics, "di_ratio": di_ratio, "accuracy": accuracy, "feature_cols": feature_cols}


def render_dataset_profile(df, label, chart_key):
    st.markdown(f"### {label}")
    cols = st.columns(4)
    with cols[0]: metric_card("Rows", f"{len(df):,}", "Training records", GOLD)
    with cols[1]: metric_card("Historical Hire Rate", f"{df['historically_hired'].mean() * 100:.1f}%", "Original label rate", TEAL)
    with cols[2]: metric_card("High Performer Rate", f"{df['would_perform_well'].mean() * 100:.1f}%", "Outcome proxy", GREEN)
    with cols[3]: metric_card("Underrepresented Share", f"{df['group'].eq('Underrepresented Group').mean() * 100:.1f}%", "Representation", BLUSH)
    group_summary = df.groupby("group").agg(
        rows=("group", "count"),
        historical_hire_rate=("historically_hired", "mean"),
        high_performer_rate=("would_perform_well", "mean"),
    ).reset_index()
    group_summary["historical_hire_rate"] *= 100
    group_summary["high_performer_rate"] *= 100
    fig = px.bar(group_summary, x="group", y=["historical_hire_rate", "high_performer_rate"], barmode="group", title="Training Data Label Pattern", labels={"value": "Rate (%)", "group": "Candidate Group", "variable": "Metric"}, color_discrete_sequence=[GOLD, TEAL])
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(style_fig(fig), use_container_width=True, key=chart_key)


def render_results_dashboard(results, key_prefix):
    accuracy = results["accuracy"]
    di_ratio = results["di_ratio"]
    group_metrics = results["group_metrics"]
    feature_cols = results["feature_cols"]
    st.markdown(f"### {results['label']}")
    cols = st.columns(4)
    with cols[0]: metric_card("Model Accuracy", f"{accuracy * 100:.1f}%", "How often predictions matched labels", BLUE)
    with cols[1]: metric_card("Disparate Impact", "N/A" if np.isnan(di_ratio) else f"{di_ratio:.2f}", "Selection-rate comparison", RED if not np.isnan(di_ratio) and di_ratio < 0.80 else GREEN)
    with cols[2]: metric_card("Features Used", f"{len(feature_cols)}", "Inputs given to model", GOLD)
    with cols[3]: metric_card("Shortlisted", f"{int(results['scored_df']['model_shortlisted'].sum()):,}", "Predicted positive outcomes", TEAL)
    status_card(di_ratio)
    chart1, chart2 = st.columns(2)
    with chart1:
        fig = px.bar(group_metrics, x="group", y="selection_rate", text=group_metrics["selection_rate"].map(lambda x: f"{x:.1f}%"), title="Selection Rate by Group", labels={"selection_rate": "Selection Rate (%)", "group": "Candidate Group"}, color="group", color_discrete_map={"Majority Group": GOLD, "Underrepresented Group": TEAL})
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis_range=[0, 100], showlegend=False)
        st.plotly_chart(style_fig(fig), use_container_width=True, key=f"selection_{key_prefix}")
    with chart2:
        fig = px.bar(group_metrics, x="group", y="avg_score", text=group_metrics["avg_score"].map(lambda x: f"{x:.1f}%"), title="Average Model Confidence by Group", labels={"avg_score": "Average Score (%)", "group": "Candidate Group"}, color="group", color_discrete_map={"Majority Group": GOLD, "Underrepresented Group": TEAL})
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis_range=[0, 100], showlegend=False)
        st.plotly_chart(style_fig(fig), use_container_width=True, key=f"confidence_{key_prefix}")
    with st.expander("Show model feature weights", expanded=False):
        importance = feature_importance(results["model"])
        fig = px.bar(importance.sort_values("weight"), x="weight", y="feature", orientation="h", title="What Did the Model Learn?", labels={"weight": "Model Weight", "feature": "Feature"}, color="weight", color_continuous_scale=[[0, RED], [0.5, YELLOW], [1, GREEN]])
        st.plotly_chart(style_fig(fig, height=500), use_container_width=True, key=f"weights_{key_prefix}")


def render_comparison(before_results, after_results):
    comparison = pd.concat([
        before_results["group_metrics"].assign(scenario="Before: Historical Data"),
        after_results["group_metrics"].assign(scenario="After: Mitigated Data"),
    ], ignore_index=True)
    fig = px.bar(comparison, x="group", y="selection_rate", color="scenario", barmode="group", text=comparison["selection_rate"].map(lambda x: f"{x:.1f}%"), title="Before / After Selection Rate Shift", labels={"selection_rate": "Selection Rate (%)", "group": "Candidate Group", "scenario": "Scenario"}, color_discrete_sequence=[RED, GREEN])
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(style_fig(fig, height=500), use_container_width=True, key="comparison_selection_shift")
    rows = []
    for label, res in [("Before: Historical Data", before_results), ("After: Mitigated Data", after_results)]:
        rows.append({"Scenario": label, "Accuracy": f"{res['accuracy'] * 100:.1f}%", "Disparate Impact Ratio": "N/A" if np.isnan(res["di_ratio"]) else f"{res['di_ratio']:.2f}", "Features Used": len(res["feature_cols"]), "Feature Set": ", ".join(res["feature_cols"])})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


st.sidebar.markdown("## Demo Controls")
st.sidebar.caption("Generate sample files, upload live data, and control mitigation settings.")
bias_strength = st.sidebar.slider("Generated data bias strength", 0.10, 1.00, 0.85, 0.05)
remove_proxy_features = st.sidebar.checkbox("Remove proxy features in mitigated run", value=True)
show_previews = st.sidebar.checkbox("Show dataset previews", value=False)
sample_biased = generate_hiring_data(bias_strength=bias_strength)
sample_corrected = create_corrected_dataset(sample_biased)
st.sidebar.markdown("### Sample CSV Files")
make_download_button(sample_biased, "Download historical data", "biased_historical_training_data.csv")
make_download_button(sample_corrected, "Download mitigated data", "mitigated_training_data.csv")
st.sidebar.markdown("### Reset")
if st.sidebar.button("Clear uploaded/session data", use_container_width=True):
    for key in ["biased_df", "mitigated_df", "before_results", "after_results"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

st.markdown(f"""
<div class="hero">
    <div class="hero-eyebrow">Gold Halo Labs • Trustworthy AI Workshop Demo</div>
    <div class="hero-title">Bias Attack Surface Analyzer</div>
    <div class="hero-subtitle">A live AI risk dashboard showing how historical hiring data, proxy features, and mitigation choices can change model outcomes in real time.</div>
</div>
""", unsafe_allow_html=True)

intro_left, intro_right = st.columns([1.2, 0.8])
with intro_left:
    st.markdown("""<div class="callout"><b>Facilitator framing:</b> The model does not use race or gender as direct training features. If biased outcomes appear, the risk is coming from historical labels, representation gaps, proxy features, or engineering decisions around the system.</div>""", unsafe_allow_html=True)
with intro_right:
    st.markdown("""<div class="teal-callout"><b>Core demo question:</b><br>Can a system become biased even when the designers believe they removed protected attributes?</div>""", unsafe_allow_html=True)

st.markdown("## 1. Live Data Intake")
upload_a, upload_b = st.columns(2)
with upload_a:
    st.markdown("### Historical Training Dataset")
    biased_upload = st.file_uploader("Upload biased/historical CSV", type=["csv"], key="biased_upload")
    if st.button("Use generated historical data", key="use_generated_biased", use_container_width=True):
        st.session_state.biased_df = sample_biased.copy()
    if biased_upload is not None:
        st.session_state.biased_df = load_csv(biased_upload)
with upload_b:
    st.markdown("### Mitigated Training Dataset")
    mitigated_upload = st.file_uploader("Upload mitigated/corrected CSV", type=["csv"], key="mitigated_upload")
    if st.button("Generate mitigated data from historical data", key="use_generated_mitigated", use_container_width=True):
        source_df = st.session_state.get("biased_df", sample_biased)
        st.session_state.mitigated_df = create_corrected_dataset(source_df)
    if mitigated_upload is not None:
        st.session_state.mitigated_df = load_csv(mitigated_upload)

biased_df = st.session_state.get("biased_df")
mitigated_df = st.session_state.get("mitigated_df")
if biased_df is not None and not validate_data(biased_df, "historical dataset"):
    st.stop()
if mitigated_df is not None and not validate_data(mitigated_df, "mitigated dataset"):
    st.stop()

tab_overview, tab_data, tab_train, tab_compare, tab_guide = st.tabs(["Executive Overview", "Data Profiles", "Live Model Runs", "Before / After", "Facilitator Guide"])

with tab_overview:
    st.markdown("## Bias Attack Surface")
    left, right = st.columns([0.85, 1.15])
    with left:
        pipeline_visual()
    with right:
        st.markdown("""
        <div class="panel">
            <h3>What this demo proves</h3>
            <p style="color:#A7ABB8; line-height:1.65;">A model can produce biased outcomes without being explicitly given protected attributes. The risk can emerge from historical decisions, proxy features, labels, and representation gaps.</p>
            <h3>What to watch</h3>
            <ul style="color:#A7ABB8; line-height:1.7;">
                <li>Model accuracy can look strong while fairness signals fail.</li>
                <li>Historical hiring labels can encode prior organizational bias.</li>
                <li>Proxy features can indirectly stand in for protected or sensitive characteristics.</li>
                <li>Changing training data and feature choices changes system behavior.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("### Demo Readiness")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Historical Dataset", "Loaded" if biased_df is not None else "Missing", "Upload or generate first", GREEN if biased_df is not None else YELLOW)
    with c2: metric_card("Mitigated Dataset", "Loaded" if mitigated_df is not None else "Optional", "Needed for comparison", GREEN if mitigated_df is not None else YELLOW)
    with c3: metric_card("Proxy Removal", "Enabled" if remove_proxy_features else "Disabled", "Mitigated model setting", TEAL if remove_proxy_features else YELLOW)

with tab_data:
    st.markdown("## Dataset Profiles")
    if biased_df is None:
        st.info("Upload or generate the historical dataset to begin.")
    else:
        render_dataset_profile(biased_df, "Historical Training Dataset", "profile_historical")
        if show_previews:
            st.dataframe(biased_df.head(40), use_container_width=True, hide_index=True)
    if mitigated_df is not None:
        st.divider()
        render_dataset_profile(mitigated_df, "Mitigated Training Dataset", "profile_mitigated")
        if show_previews:
            st.dataframe(mitigated_df.head(40), use_container_width=True, hide_index=True)

with tab_train:
    st.markdown("## Live Model Runs")
    if biased_df is None:
        st.info("Load the historical dataset first.")
    else:
        st.markdown("### Run 1 — Historical Model Risk Analysis")
        st.markdown("""<div class="callout"><b>Say before running:</b> We are not giving the model race or gender as direct training features. We are asking whether the historical data and feature choices still create uneven outcomes.</div>""", unsafe_allow_html=True)
        if st.button("Analyze historical model risk", type="primary", use_container_width=True, key="train_before"):
            with st.spinner("Training historical model and calculating fairness metrics..."):
                st.session_state.before_results = get_model_results(biased_df, "Historical Model Risk Analysis", remove_proxy_features=False)
        if "before_results" in st.session_state:
            render_results_dashboard(st.session_state.before_results, "historical_run")
    if mitigated_df is not None:
        st.divider()
        st.markdown("### Run 2 — Mitigated Model Risk Analysis")
        st.markdown("""<div class="teal-callout"><b>Say before running:</b> Now we change the engineering inputs: better representation in the training data and, if enabled, reduced reliance on proxy features.</div>""", unsafe_allow_html=True)
        if st.button("Analyze mitigated model risk", type="primary", use_container_width=True, key="train_after"):
            with st.spinner("Training mitigated model and calculating fairness metrics..."):
                st.session_state.after_results = get_model_results(mitigated_df, "Mitigated Model Risk Analysis", remove_proxy_features=remove_proxy_features)
        if "after_results" in st.session_state:
            render_results_dashboard(st.session_state.after_results, "mitigated_run")

with tab_compare:
    st.markdown("## Before / After Comparison")
    if "before_results" not in st.session_state or "after_results" not in st.session_state:
        st.info("Run both the historical and mitigated model analyses to unlock the comparison dashboard.")
    else:
        render_comparison(st.session_state.before_results, st.session_state.after_results)
        st.markdown("""<div class="callout"><b>Closing line:</b> We did not fix the AI by saying the word fairness. We changed the training data, the feature design, and the monitoring evidence.</div>""", unsafe_allow_html=True)

with tab_guide:
    st.markdown("## Facilitator Guide")
    guide_left, guide_right = st.columns(2)
    with guide_left:
        st.markdown("""
        <div class="panel"><h3>20–30 Minute Run of Show</h3>
        <ol style="color:#A7ABB8; line-height:1.7;">
        <li><b>Set up:</b> Explain that historical hiring data is not objective truth.</li>
        <li><b>Load data:</b> Upload or generate the historical dataset live.</li>
        <li><b>Train:</b> Run historical model risk analysis.</li>
        <li><b>Reveal:</b> Show accuracy and disparate impact side-by-side.</li>
        <li><b>Mitigate:</b> Upload or generate improved dataset.</li>
        <li><b>Retrain:</b> Run mitigated model risk analysis.</li>
        <li><b>Compare:</b> Discuss what improved and what tradeoffs were introduced.</li>
        </ol></div>
        """, unsafe_allow_html=True)
    with guide_right:
        st.markdown("""
        <div class="panel"><h3>Audience Prompts</h3>
        <ul style="color:#A7ABB8; line-height:1.7;">
        <li>Did the model use protected attributes directly?</li>
        <li>Which features behave like proxies?</li>
        <li>Did accuracy tell the full story?</li>
        <li>What changed after mitigation?</li>
        <li>What tradeoff did we introduce?</li>
        <li>What would you monitor after deployment?</li>
        </ul></div>
        """, unsafe_allow_html=True)
    st.markdown("### Required CSV Schema")
    schema_df = pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Example": ["Majority Group or Underrepresented Group", "Man or Woman", "Elite, State, Community/Nontraditional", "0 or 1", "6.5", "82.0", "88.0", "79.0", "Top Tech, Mid Market, Small Business", "0 or 1", "0 or 1"],
        "Purpose": ["Fairness analysis only; not used as model feature", "Inspection only; not used as model feature", "Potential proxy feature", "Potential proxy feature", "Model feature", "Model feature", "Model feature", "Potential proxy feature", "Potential proxy feature", "Training label based on historical decisions", "Outcome proxy used for demo discussion"],
    })
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

st.markdown("""
<div class="footer">
    Gold Halo Labs • Trustworthy AI • Cybersecurity • Systems Engineering<br>
    Built for live workshop demonstration purposes using fictional synthetic data.
</div>
""", unsafe_allow_html=True)
