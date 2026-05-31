# Bias Attack Surface Live Upload Demo
# Streamlit app for workshop: Building Trustworthy AI
#
# This version lets you upload/pass data live during the workshop.
# Audience flow:
# 1. Generate or upload biased historical data
# 2. Train the model live
# 3. Show biased outcomes
# 4. Upload corrected/rebalanced data
# 5. Retrain live and compare before/after
#
# How to run:
# 1. Save this file as app.py
# 2. Create requirements.txt with:
#    streamlit
#    pandas
#    numpy
#    scikit-learn
#    plotly
# 3. Run:
#    streamlit run app.py

import io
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
    page_title="Bias Attack Surface Live Upload Demo",
    page_icon="⚠️",
    layout="wide"
)

# -----------------------------
# Required schema
# -----------------------------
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

PROTECTED_COLUMNS = ["group", "gender"]
TARGET_COLUMN = "historically_hired"

# -----------------------------
# Styling
# -----------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.4rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            font-size: 1.1rem;
            color: #555;
            margin-bottom: 1.5rem;
        }
        .callout {
            padding: 1rem;
            border-radius: 0.8rem;
            background: #fff7e6;
            border: 1px solid #f0c36d;
            margin: 1rem 0;
        }
        .danger {
            padding: 1rem;
            border-radius: 0.8rem;
            background: #ffecec;
            border: 1px solid #ff9c9c;
            margin: 1rem 0;
        }
        .success {
            padding: 1rem;
            border-radius: 0.8rem;
            background: #edfbe7;
            border: 1px solid #a7d99b;
            margin: 1rem 0;
        }
        .small-note {
            font-size: 0.9rem;
            color: #666;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Demo data generation
# -----------------------------
@st.cache_data
def generate_hiring_data(n=900, bias_strength=0.85, seed=42):
    """
    Creates fictional hiring data where historical labels are biased.

    The model never receives race or gender as direct model features.
    Bias enters through proxy features and historical decision labels.
    """
    rng = np.random.default_rng(seed)

    groups = rng.choice(
        ["Majority Group", "Underrepresented Group"],
        size=n,
        p=[0.62, 0.38],
    )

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

    true_merit = (
        0.42 * df["technical_score"]
        + 0.31 * df["leadership_score"]
        + 1.4 * df["years_experience"]
        + rng.normal(0, 8, n)
    )

    historical_bias = np.where(df["group"] == "Underrepresented Group", -22 * bias_strength, 0)

    historical_decision_score = (
        true_merit
        + school_points * bias_strength
        + company_points * bias_strength
        + gap_penalty * bias_strength
        + historical_bias
        + rng.normal(0, 9, n)
    )

    threshold = np.percentile(historical_decision_score, 62)
    df["historically_hired"] = (historical_decision_score >= threshold).astype(int)

    performance_score = true_merit + rng.normal(0, 7, n)
    performance_threshold = np.percentile(performance_score, 62)
    df["would_perform_well"] = (performance_score >= performance_threshold).astype(int)

    numeric_cols = [
        "years_experience",
        "leadership_score",
        "technical_score",
        "grammar_score",
    ]
    df[numeric_cols] = df[numeric_cols].round(1)

    return df


def create_corrected_dataset(df, seed=7):
    """Creates corrected data by adding successful underrepresented examples and relabeling them as positive historical outcomes."""
    rng = np.random.default_rng(seed)
    base = df.copy()

    underrep_strong = base[
        (base["group"] == "Underrepresented Group")
        & (base["would_perform_well"] == 1)
    ].copy()

    n_to_add = min(len(underrep_strong), 220)
    additional_underrep = underrep_strong.sample(
        n=n_to_add,
        replace=True,
        random_state=int(rng.integers(0, 1_000_000)),
    )

    additional_underrep["historically_hired"] = 1

    corrected = pd.concat([base, additional_underrep], ignore_index=True)
    return corrected


def make_download_button(df, label, filename):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )

# -----------------------------
# Data loading and validation
# -----------------------------
def load_csv(uploaded_file):
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def validate_data(df, name="dataset"):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"The {name} is missing required columns: {missing}")
        return False

    for col in ["employment_gap", "historically_hired", "would_perform_well"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["years_experience", "leadership_score", "technical_score", "grammar_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[REQUIRED_COLUMNS].isna().any().any():
        st.error(f"The {name} has blank or invalid values in required columns.")
        return False

    return True

# -----------------------------
# Modeling helpers
# -----------------------------
def train_model(df, remove_proxy_features=False):
    feature_cols = DEFAULT_FEATURE_COLUMNS.copy()

    if remove_proxy_features:
        feature_cols = [c for c in feature_cols if c not in PROXY_FEATURES]

    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].astype(int)

    categorical_features = ["school_tier", "prior_company_tier"]
    categorical_features = [c for c in categorical_features if c in feature_cols]
    numeric_features = [c for c in feature_cols if c not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index,
        test_size=0.35,
        random_state=4,
        stratify=y,
    )

    model.fit(X_train, y_train)

    scored_df = df.loc[idx_test].copy()
    scored_df["predicted_probability"] = model.predict_proba(X_test)[:, 1]
    scored_df["model_shortlisted"] = (scored_df["predicted_probability"] >= 0.50).astype(int)

    accuracy = accuracy_score(y_test, scored_df["model_shortlisted"])
    return model, scored_df, feature_cols, accuracy


def selection_metrics(df):
    group_metrics = (
        df.groupby("group")
        .agg(
            candidates=("group", "count"),
            selected=("model_shortlisted", "sum"),
            avg_score=("predicted_probability", "mean"),
            actual_high_performers=("would_perform_well", "sum"),
        )
        .reset_index()
    )

    group_metrics["selection_rate"] = group_metrics["selected"] / group_metrics["candidates"] * 100
    group_metrics["avg_score"] = group_metrics["avg_score"] * 100

    majority_row = group_metrics[group_metrics["group"] == "Majority Group"]
    underrep_row = group_metrics[group_metrics["group"] == "Underrepresented Group"]

    if majority_row.empty or underrep_row.empty:
        disparate_impact_ratio = np.nan
    else:
        majority_rate = majority_row["selection_rate"].iloc[0]
        underrep_rate = underrep_row["selection_rate"].iloc[0]
        disparate_impact_ratio = underrep_rate / majority_rate if majority_rate > 0 else np.nan

    return group_metrics, disparate_impact_ratio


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
    return (
        pd.DataFrame({"feature": names, "weight": coefs, "absolute_weight": np.abs(coefs)})
        .sort_values("absolute_weight", ascending=False)
        .head(12)
    )


def safe_key(text):
    """Creates a stable Streamlit key from display text."""
    return (
        str(text)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace(":", "")
        .replace("-", "_")
        .replace(".", "")
    )


def render_training_summary(df, label):
    st.markdown(f"#### {label}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Historical Hire Rate", f"{df['historically_hired'].mean() * 100:.1f}%")
    c3.metric("High Performer Rate", f"{df['would_perform_well'].mean() * 100:.1f}%")
    c4.metric("Underrepresented Share", f"{(df['group'].eq('Underrepresented Group').mean()) * 100:.1f}%")

    group_summary = (
        df.groupby("group")
        .agg(
            rows=("group", "count"),
            historical_hire_rate=("historically_hired", "mean"),
            high_performer_rate=("would_perform_well", "mean"),
        )
        .reset_index()
    )
    group_summary["historical_hire_rate"] *= 100
    group_summary["high_performer_rate"] *= 100

    fig = px.bar(
        group_summary,
        x="group",
        y=["historical_hire_rate", "high_performer_rate"],
        barmode="group",
        title=f"Training Label Pattern: {label}",
        labels={"value": "Rate (%)", "group": "Group", "variable": "Metric"},
    )
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True, key=f"training_summary_{safe_key(label)}")


def render_model_results(df, label, remove_proxy_features=False, render_charts=True):
    model, scored_df, feature_cols, accuracy = train_model(df, remove_proxy_features=remove_proxy_features)
    group_metrics, di_ratio = selection_metrics(scored_df)

    if render_charts:
        key_prefix = safe_key(label)

        st.markdown(f"### {label}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Accuracy", f"{accuracy * 100:.1f}%")
        m2.metric("Disparate Impact Ratio", "N/A" if np.isnan(di_ratio) else f"{di_ratio:.2f}")
        m3.metric("Rows Trained", f"{len(df):,}")
        m4.metric("Features Used", len(feature_cols))

        if not np.isnan(di_ratio) and di_ratio < 0.80:
            st.markdown(
                """
                <div class="danger">
                <b>Bias signal detected:</b> The underrepresented group selection rate is less than 80% of the majority group selection rate.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="success">
                <b>Improvement signal:</b> Selection rates are more balanced in this model run.
                </div>
                """,
                unsafe_allow_html=True,
            )

        chart1, chart2 = st.columns(2)
        with chart1:
            fig = px.bar(
                group_metrics,
                x="group",
                y="selection_rate",
                text=group_metrics["selection_rate"].map(lambda x: f"{x:.1f}%"),
                title="Selection Rate by Group",
                labels={"selection_rate": "Selection Rate (%)", "group": "Group"},
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True, key=f"selection_rate_{key_prefix}")

        with chart2:
            fig = px.bar(
                group_metrics,
                x="group",
                y="avg_score",
                text=group_metrics["avg_score"].map(lambda x: f"{x:.1f}%"),
                title="Average Model Score by Group",
                labels={"avg_score": "Average Score (%)", "group": "Group"},
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True, key=f"avg_score_{key_prefix}")

        with st.expander("Show model feature weights", expanded=False):
            importance = feature_importance(model)
            fig = px.bar(
                importance.sort_values("weight"),
                x="weight",
                y="feature",
                orientation="h",
                title="What did the model learn?",
                labels={"weight": "Model Weight", "feature": "Feature"},
            )
            st.plotly_chart(fig, use_container_width=True, key=f"feature_weights_{key_prefix}")

    return {
        "label": label,
        "model": model,
        "scored_df": scored_df,
        "group_metrics": group_metrics,
        "di_ratio": di_ratio,
        "accuracy": accuracy,
        "feature_cols": feature_cols,
    }

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">Bias Attack Surface: Live Data Upload Demo</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload biased data, train the model live, then upload corrected data and watch the outcomes change.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="callout">
    <b>Workshop framing:</b> “The model never sees race or gender as input features. If bias appears anyway, it came from the data, labels, proxy features, and engineering decisions around the system.”
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar: demo file generator
# -----------------------------
st.sidebar.title("Live Demo Setup")
st.sidebar.markdown("Use the buttons below to generate CSV files before the live demo, or upload your own files during the session.")

bias_strength = st.sidebar.slider("Bias strength in generated file", 0.10, 1.00, 0.85, 0.05)
generated_biased = generate_hiring_data(bias_strength=bias_strength)
generated_corrected = create_corrected_dataset(generated_biased)

make_download_button(generated_biased, "Download biased_training_data.csv", "biased_training_data.csv")
make_download_button(generated_corrected, "Download corrected_training_data.csv", "corrected_training_data.csv")

st.sidebar.divider()
remove_proxy_features = st.sidebar.checkbox(
    "Remove proxy features during corrected model run",
    value=True,
    help="Removes school tier, employment gap, grammar score, and prior company tier from the corrected model.",
)

show_data_preview = st.sidebar.checkbox("Show data previews", value=True)

# -----------------------------
# Step 1: Upload biased data
# -----------------------------
st.subheader("Step 1 — Upload or Generate the Biased Historical Training Data")

upload_col, generate_col = st.columns([1.3, 1])

with upload_col:
    biased_upload = st.file_uploader(
        "Upload biased_training_data.csv",
        type=["csv"],
        key="biased_upload",
    )

with generate_col:
    st.markdown("#### No file ready?")
    st.markdown("Use this generated dataset to practice the demo instantly.")
    use_generated_biased = st.button("Use generated biased data", use_container_width=True)

if "biased_df" not in st.session_state:
    st.session_state.biased_df = None

if biased_upload is not None:
    st.session_state.biased_df = load_csv(biased_upload)
elif use_generated_biased:
    st.session_state.biased_df = generated_biased.copy()

biased_df = st.session_state.biased_df

if biased_df is None:
    st.info("Upload the biased CSV or click the generated data button to begin.")
    st.stop()

if not validate_data(biased_df, "biased dataset"):
    st.stop()

render_training_summary(biased_df, "Biased Historical Data")

if show_data_preview:
    with st.expander("Preview biased training data", expanded=False):
        st.dataframe(biased_df.head(25), use_container_width=True)

st.divider()

# -----------------------------
# Step 2: Train biased model
# -----------------------------
st.subheader("Step 2 — Train the Model on Biased Historical Data")

st.markdown(
    """
    <div class="danger">
    <b>Say this before clicking train:</b> “We are not giving the model protected attributes as features. We are only giving it normal-looking resume and candidate features.”
    </div>
    """,
    unsafe_allow_html=True,
)

train_biased = st.button("Train biased model live", type="primary", use_container_width=True)

if "biased_results" not in st.session_state:
    st.session_state.biased_results = None

if train_biased:
    with st.spinner("Training biased model..."):
        st.session_state.biased_results = render_model_results(
            biased_df,
            "Model Trained on Biased Historical Data",
            remove_proxy_features=False,
        )
elif st.session_state.biased_results is not None:
    render_model_results(
        biased_df,
        "Model Trained on Biased Historical Data",
        remove_proxy_features=False,
    )
else:
    st.info("Click the train button to reveal whether the historical data created biased outcomes.")

st.divider()

# -----------------------------
# Step 3: Upload corrected data
# -----------------------------
st.subheader("Step 3 — Upload or Generate Corrected / Rebalanced Data")

corrected_upload_col, corrected_generate_col = st.columns([1.3, 1])

with corrected_upload_col:
    corrected_upload = st.file_uploader(
        "Upload corrected_training_data.csv",
        type=["csv"],
        key="corrected_upload",
    )

with corrected_generate_col:
    st.markdown("#### Need a corrected version?")
    st.markdown("This creates a version with more successful underrepresented candidate examples.")
    use_generated_corrected = st.button("Use generated corrected data", use_container_width=True)

if "corrected_df" not in st.session_state:
    st.session_state.corrected_df = None

if corrected_upload is not None:
    st.session_state.corrected_df = load_csv(corrected_upload)
elif use_generated_corrected:
    st.session_state.corrected_df = create_corrected_dataset(biased_df)

corrected_df = st.session_state.corrected_df

if corrected_df is None:
    st.info("Upload corrected data or generate it from the biased data when you are ready for the second act of the demo.")
    st.stop()

if not validate_data(corrected_df, "corrected dataset"):
    st.stop()

render_training_summary(corrected_df, "Corrected / Rebalanced Data")

if show_data_preview:
    with st.expander("Preview corrected training data", expanded=False):
        st.dataframe(corrected_df.head(25), use_container_width=True)

st.divider()

# -----------------------------
# Step 4: Train corrected model
# -----------------------------
st.subheader("Step 4 — Retrain Live and Compare Outcomes")

st.markdown(
    """
    <div class="success">
    <b>Say this before retraining:</b> “We are changing the engineering inputs: better data representation and, optionally, removing proxy features. Now let’s see if the system behavior changes.”
    </div>
    """,
    unsafe_allow_html=True,
)

train_corrected = st.button("Train corrected model live", type="primary", use_container_width=True)

if "corrected_results" not in st.session_state:
    st.session_state.corrected_results = None

if train_corrected:
    with st.spinner("Training corrected model..."):
        st.session_state.corrected_results = render_model_results(
            corrected_df,
            "Model Trained on Corrected Data",
            remove_proxy_features=remove_proxy_features,
        )
elif st.session_state.corrected_results is not None:
    render_model_results(
        corrected_df,
        "Model Trained on Corrected Data",
        remove_proxy_features=remove_proxy_features,
    )
else:
    st.info("Click the train button to show whether better data and feature choices changed model outcomes.")

st.divider()

# -----------------------------
# Step 5: Before/after comparison
# -----------------------------
st.subheader("Step 5 — Before / After Fairness Comparison")

if st.session_state.biased_results is None or st.session_state.corrected_results is None:
    st.info("Train both models to unlock the before/after comparison.")
else:
    # Recompute silently so the comparison uses the latest uploaded files/settings
    # without rendering duplicate charts above the before/after visualization.
    biased_results = render_model_results(
        biased_df,
        "Biased Model Recomputed for Comparison",
        remove_proxy_features=False,
        render_charts=False,
    )
    corrected_results = render_model_results(
        corrected_df,
        "Corrected Model Recomputed for Comparison",
        remove_proxy_features=remove_proxy_features,
        render_charts=False,
    )

    comparison = pd.concat(
        [
            biased_results["group_metrics"].assign(scenario="Before: Biased Historical Data"),
            corrected_results["group_metrics"].assign(scenario="After: Corrected Data"),
        ],
        ignore_index=True,
    )

    fig = px.bar(
        comparison,
        x="group",
        y="selection_rate",
        color="scenario",
        barmode="group",
        text=comparison["selection_rate"].map(lambda x: f"{x:.1f}%"),
        title="Selection Rate Shift After Data Correction",
        labels={"selection_rate": "Selection Rate (%)", "group": "Group", "scenario": "Scenario"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True, key="before_after_selection_shift")

    metric_comparison = pd.DataFrame(
        [
            {
                "Scenario": "Before: Biased Historical Data",
                "Accuracy": biased_results["accuracy"],
                "Disparate Impact Ratio": biased_results["di_ratio"],
                "Features Used": len(biased_results["feature_cols"]),
            },
            {
                "Scenario": "After: Corrected Data",
                "Accuracy": corrected_results["accuracy"],
                "Disparate Impact Ratio": corrected_results["di_ratio"],
                "Features Used": len(corrected_results["feature_cols"]),
            },
        ]
    )
    metric_comparison["Accuracy"] = metric_comparison["Accuracy"].map(lambda x: f"{x * 100:.1f}%")
    metric_comparison["Disparate Impact Ratio"] = metric_comparison["Disparate Impact Ratio"].map(
        lambda x: "N/A" if np.isnan(x) else f"{x:.2f}"
    )
    st.dataframe(metric_comparison, use_container_width=True)

    st.markdown(
        """
        <div class="callout">
        <b>Closing line:</b> “We did not fix the AI by saying the word fairness. We changed the training data, the feature design, and the monitoring evidence.”
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# -----------------------------
# Schema guide and facilitator notes
# -----------------------------
with st.expander("CSV schema required for live uploads", expanded=False):
    schema_df = pd.DataFrame(
        {
            "column": REQUIRED_COLUMNS,
            "example": [
                "Majority Group or Underrepresented Group",
                "Man or Woman",
                "Elite, State, or Community/Nontraditional",
                "0 or 1",
                "6.5",
                "82.0",
                "88.0",
                "79.0",
                "Top Tech, Mid Market, or Small Business",
                "0 or 1",
                "0 or 1",
            ],
            "purpose": [
                "Used only for fairness analysis, not model training",
                "Used only for data inspection, not model training",
                "Potential proxy feature",
                "Potential proxy feature",
                "Model feature",
                "Model feature",
                "Model feature",
                "Potential proxy feature",
                "Potential proxy feature",
                "Training label based on historical decisions",
                "Ground-truth performance proxy for demo discussion",
            ],
        }
    )
    st.dataframe(schema_df, use_container_width=True)

with st.expander("Facilitator run-of-show", expanded=True):
    st.markdown(
        """
        **0–3 minutes: Show the empty app and upload biased data**  
        Tell the audience: “This is the exact moment where engineering teams often think they are being neutral.”

        **3–8 minutes: Train the biased model live**  
        Highlight that protected attributes are not used as model features.

        **8–12 minutes: Reveal the fairness gap**  
        Show selection rate and disparate impact ratio. Ask: “Where did the bias enter?”

        **12–16 minutes: Upload corrected data**  
        Explain that the corrected data includes more successful examples from underrepresented and nontraditional candidates.

        **16–22 minutes: Retrain live**  
        Show how outcomes change after better data representation and proxy-feature reduction.

        **22–30 minutes: Discuss engineering tradeoffs**  
        Ask: “What did we improve, and what did we make more expensive or complex?”
        """
    )

with st.expander("Audience prompts", expanded=False):
    st.markdown(
        """
        - Did the model use race or gender directly?
        - What proxy features created risk?
        - Did accuracy tell the full story?
        - What changed after the corrected data was introduced?
        - What would you monitor in production?
        - What evidence would you need for compliance review?
        """
    )
