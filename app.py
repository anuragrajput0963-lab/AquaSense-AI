import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="AquaSense AI", page_icon="💧", layout="wide")

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
LABEL = "Potability"
DATA_URL = "https://huggingface.co/datasets/kheejay88/water_potability/resolve/main/water_potability.csv"

# Advisory screening values for this academic prototype.
# These are not a complete drinking-water standard or a safety certification.
SCREEN_LIMITS = {
    "ph": (6.5, 8.5, "pH", "outside the commonly used 6.5–8.5 operational range"),
    "Solids": (None, 500, "TDS", "above the 500 mg/L screening reference"),
    "Chloramines": (None, 4, "Chloramines", "above the 4 mg/L screening reference"),
    "Sulfate": (None, 200, "Sulfate", "above the 200 mg/L screening reference"),
    "Trihalomethanes": (None, 100, "Trihalomethanes", "above the 100 µg/L screening reference"),
    "Turbidity": (None, 5, "Turbidity", "above the 5 NTU screening reference"),
    "Hardness": (None, 200, "Hardness", "above the 200 mg/L aesthetic screening reference"),
}

LABELS = {
    "ph": "pH",
    "Hardness": "Hardness (mg/L as CaCO₃)",
    "Solids": "Total dissolved solids (mg/L)",
    "Chloramines": "Chloramines (mg/L)",
    "Sulfate": "Sulfate (mg/L)",
    "Conductivity": "Conductivity (µS/cm)",
    "Organic_carbon": "Organic carbon (mg/L)",
    "Trihalomethanes": "Trihalomethanes (µg/L)",
    "Turbidity": "Turbidity (NTU)",
}

DEFAULTS = {
    "ph": 7.2, "Hardness": 196.0, "Solids": 18000.0,
    "Chloramines": 7.0, "Sulfate": 330.0, "Conductivity": 420.0,
    "Organic_carbon": 14.0, "Trihalomethanes": 65.0, "Turbidity": 3.8
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(135deg,#071827 0%,#0b2234 55%,#102c40 100%);color:#eaf6ff}
[data-testid="stSidebar"]{background:#081a29;border-right:1px solid #1d4056}
h1,h2,h3{font-family:'Manrope',sans-serif;color:#f3fbff}
.hero{padding:25px 29px;border:1px solid #1d5065;border-radius:20px;background:linear-gradient(115deg,#0a435b,#0c253b);margin-bottom:18px}
.kicker{color:#73d8e8;letter-spacing:2px;font-size:11px;font-weight:700}
.hero-title{font-family:'Manrope';font-size:36px;font-weight:800;margin:5px 0;color:white}
.hero-sub{color:#b9d4e2;font-size:14px}
.metric{background:linear-gradient(145deg,#102d42,#0b2234);border:1px solid #21465c;border-radius:15px;padding:16px;min-height:100px}
.metric-label{font-size:11px;color:#9bb9c9;text-transform:uppercase;letter-spacing:1px}
.metric-value{font-family:'Manrope';font-size:25px;font-weight:800;color:#f5fbff;margin-top:5px}
.metric-note{font-size:11px;color:#75d5dd}
.panel{background:#0d2639;border:1px solid #1d4056;border-radius:16px;padding:17px}
div.stButton>button{background:linear-gradient(90deg,#08a6b7,#1ccee0);color:#041c2b;border:0;border-radius:10px;font-weight:700;min-height:43px}
div.stButton>button:hover{background:#65e4ed;color:#041c2b}
</style>
""", unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource(show_spinner="Training and evaluating models...")
def train_models(df):
    X = df[FEATURES]
    y = df[LABEL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=14, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=220, max_depth=14, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced"
        )
    }
    fitted, rows = {}, []
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0)
        })
    metrics = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
    best_name = metrics.iloc[0]["Model"]
    best = fitted[best_name]
    best_pred = best.predict(X_test)
    ranges = X_train.quantile([0.01, 0.99])
    return best, best_name, metrics, confusion_matrix(y_test, best_pred), ranges, len(df), int(y.sum()), int((y == 0).sum())

def screen_parameters(values):
    flags = []
    for key, (low, high, title, message) in SCREEN_LIMITS.items():
        value = float(values[key])
        if low is not None and value < low:
            flags.append(f"{title}: {value:g} is {message}.")
        if high is not None and value > high:
            flags.append(f"{title}: {value:g} is {message}.")
    return flags

def out_of_range(values, ranges):
    warnings = []
    for key in FEATURES:
        lo, hi = float(ranges.loc[0.01, key]), float(ranges.loc[0.99, key])
        val = float(values[key])
        if val < lo or val > hi:
            warnings.append(f"{LABELS[key]} ({val:g}) is outside the training dataset's central 98% range ({lo:.2f}–{hi:.2f}).")
    return warnings

st.sidebar.markdown("## 💧 AquaSense AI")
st.sidebar.caption("WATER INTELLIGENCE PLATFORM")
page = st.sidebar.radio("NAVIGATION", ["Overview", "AI Prediction", "Batch Analysis", "Model Insights", "About Project"])
st.sidebar.markdown("---")
st.sidebar.success("ML classification engine ready")
st.sidebar.caption("Software-only • No sensor required")

st.markdown("""
<div class="hero">
 <div class="kicker">INTELLIGENT WATER ANALYTICS</div>
 <div class="hero-title">AquaSense <span style="color:#68dce8">AI</span> 2.0</div>
 <div class="hero-sub">Machine-learning classification with independent parameter screening</div>
</div>
""", unsafe_allow_html=True)

try:
    raw = load_data()
    missing = [c for c in FEATURES + [LABEL] if c not in raw.columns]
    if missing:
        st.error("Dataset is missing columns: " + ", ".join(missing))
        st.stop()
    data = raw[FEATURES + [LABEL]].copy()
    data[LABEL] = pd.to_numeric(data[LABEL], errors="coerce")
    data = data.dropna(subset=[LABEL])
    data[LABEL] = data[LABEL].astype(int)
    model, model_name, model_metrics, cm, train_ranges, total_rows, potable_n, nonpotable_n = train_models(data)
except Exception as e:
    st.error("Could not load the public dataset or train the model. Check the app's internet access and dataset URL.")
    st.code(str(e))
    st.stop()

if page == "Overview":
    st.subheader("Overview")
    st.caption("Benchmark dataset summary and held-out model evaluation.")
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Samples", f"{total_rows:,}", "Benchmark records")
    with c2: metric_card("Potable labels", f"{potable_n:,}", "Dataset label = 1")
    with c3: metric_card("Non-potable labels", f"{nonpotable_n:,}", "Dataset label = 0")
    with c4: metric_card("Top model", model_name, "Selected by test F1-score")
    left,right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Dataset label distribution")
        d = pd.DataFrame({"Dataset label":["Non-potable (0)","Potable (1)"],"Samples":[nonpotable_n,potable_n]})
        fig = px.pie(d, names="Dataset label", values="Samples", hole=.65,
                     color="Dataset label", color_discrete_map={"Potable (1)":"#29c9bd","Non-potable (0)":"#f0a35e"})
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(t=5,b=5))
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Model comparison")
        melt = model_metrics.melt(id_vars="Model",var_name="Metric",value_name="Score")
        fig = px.bar(melt,x="Metric",y="Score",color="Model",barmode="group",
                     color_discrete_sequence=["#35c7d0","#6d9ef8","#e5aa68"])
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          yaxis=dict(range=[0,1]),margin=dict(t=5,b=5))
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)
    st.info("Dataset labels are not equivalent to a regulatory determination of drinking-water safety.")

elif page == "AI Prediction":
    st.subheader("Water sample assessment")
    st.caption("Enter measured values. The application reports an ML label separately from parameter-screening flags.")
    with st.form("prediction_form"):
        cols = st.columns(3)
        values = {}
        for i, feature in enumerate(FEATURES):
            with cols[i % 3]:
                values[feature] = st.number_input(
                    LABELS[feature], value=float(DEFAULTS[feature]), format="%.3f",
                    min_value=0.0 if feature != "ph" else 0.0,
                    max_value=14.0 if feature == "ph" else None
                )
        submitted = st.form_submit_button("✨ Analyse water quality", use_container_width=True)
    if submitted:
        sample = pd.DataFrame([values],columns=FEATURES)
        pred = int(model.predict(sample)[0])
        probs = model.predict_proba(sample)[0]
        confidence = float(probs[pred])
        flags = screen_parameters(values)
        ood = out_of_range(values, train_ranges)
        st.markdown("---")
        st.markdown("### 1. Machine-learning output")
        a,b = st.columns(2)
        with a: metric_card("Dataset class predicted", "Potable (1)" if pred == 1 else "Non-potable (0)", model_name)
        with b: metric_card("Classifier score", f"{confidence:.1%}", "Model probability for predicted dataset class")
        st.caption("This is a prediction of the dataset's label, not a probability that the sample is safe to drink.")
        st.markdown("### 2. Parameter screening")
        if flags:
            st.error("Potential quality concerns detected")
            for flag in flags:
                st.write("⚠️ " + flag)
        else:
            st.success("No configured screening flags detected")
            st.write("This does not establish potability; several important contaminants are not measured by these nine inputs.")
        if ood:
            st.warning("Input values outside the model's central training-data range:")
            for warning in ood:
                st.write("• " + warning)
        st.markdown("### 3. Overall assessment")
        if flags:
            st.error("POTENTIAL QUALITY CONCERN — do not interpret the ML label as evidence of safety. Further laboratory testing is needed.")
        elif ood or confidence < 0.65:
            st.warning("NEEDS FURTHER TESTING — model confidence is limited and/or inputs differ from typical training data.")
        else:
            st.info("NO MAJOR CONFIGURED FLAGS — this is only a preliminary software screen, not a declaration that water is potable.")
        st.warning("For real drinking-water decisions, use an accredited laboratory and the applicable local drinking-water standard. This academic prototype is not a certified testing instrument.")

elif page == "Batch Analysis":
    st.subheader("Batch CSV analysis")
    st.caption("Upload a CSV with all nine feature columns. A Potability target column is optional.")
    uploaded = st.file_uploader("Upload CSV",type=["csv"])
    if uploaded:
        try:
            batch = pd.read_csv(uploaded)
            absent = [c for c in FEATURES if c not in batch.columns]
            if absent:
                st.error("Missing columns: " + ", ".join(absent))
            else:
                preds = model.predict(batch[FEATURES])
                probs = model.predict_proba(batch[FEATURES]).max(axis=1)
                result = batch.copy()
                result["AI_dataset_class"] = np.where(preds==1,"Potable label (1)","Non-potable label (0)")
                result["Classifier_score"] = np.round(probs,4)
                flags_text = []
                for _, row in batch.iterrows():
                    flags = screen_parameters(row.to_dict())
                    flags_text.append(" | ".join(flags) if flags else "No configured flags")
                result["Screening_flags"] = flags_text
                st.success(f"Analysed {len(result):,} records.")
                st.dataframe(result,use_container_width=True,hide_index=True)
                st.download_button("⬇ Download results",result.to_csv(index=False).encode("utf-8"),
                                   "aquasense_ai_results.csv","text/csv",use_container_width=True)
                st.caption("Batch results are screening outputs only, not drinking-water safety certificates.")
        except Exception as e:
            st.error(f"Could not process CSV: {e}")
    else:
        st.markdown("Expected feature columns:")
        st.code(", ".join(FEATURES))

elif page == "Model Insights":
    st.subheader("Model evaluation")
    st.caption("Metrics use a stratified 80/20 train/test split with a fixed random seed.")
    st.dataframe(model_metrics.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1-score"]}),
                 use_container_width=True,hide_index=True)
    st.markdown("### Confusion matrix — " + model_name)
    fig = px.imshow(cm,text_auto=True,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],
                    color_continuous_scale="Teal",labels=dict(x="Predicted label",y="Actual label",color="Count"))
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Feature correlation")
    corr = data[FEATURES+[LABEL]].corr(numeric_only=True)
    heat = px.imshow(corr,text_auto=".2f",aspect="auto",color_continuous_scale="RdBu_r",zmin=-1,zmax=1)
    heat.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(heat,use_container_width=True)
    st.info("The dataset has missing values and class imbalance. Metrics describe performance on this benchmark split only.")

else:
    st.subheader("About AquaSense AI 2.0")
    st.markdown("""
**Purpose:** Academic software prototype for classifying water-potability labels from a public benchmark dataset.

**Workflow**
1. Load the labelled dataset.
2. Impute missing input features using training-set medians.
3. Split the data into stratified training and test sets.
4. Train Random Forest, Extra Trees and Logistic Regression.
5. Select the model with the highest held-out F1-score.
6. Display the predicted dataset label alongside independent parameter-screening flags.

**Important distinction:** The machine-learning model predicts a label learned from the dataset. The screening layer checks only a small set of entered parameters against configurable reference values. Neither is a complete drinking-water assessment.

**Dataset:** [Water Potability dataset](https://huggingface.co/datasets/kheejay88/water_potability)

**Technology:** Python · Streamlit · Scikit-learn · Pandas · Plotly
""")
    st.caption("Academic demonstration only. Not a certified water-testing or regulatory compliance system.")
