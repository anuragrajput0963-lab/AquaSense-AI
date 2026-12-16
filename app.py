import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from io import BytesIO

st.set_page_config(page_title="AquaSense AI", page_icon="💧", layout="wide", initial_sidebar_state="expanded")

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity",
            "Organic_carbon", "Trihalomethanes", "Turbidity"]
LABEL = "Potability"
DATA_URL = "https://huggingface.co/datasets/kheejay88/water_potability/resolve/main/water_potability.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#071827 0%,#0b2234 55%,#102c40 100%); color:#eaf6ff;}
[data-testid="stSidebar"] {background:#081a29; border-right:1px solid #1d4056;}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:#f3fbff;}
.hero {padding:26px 30px; border:1px solid #1d5065; border-radius:20px;
background:linear-gradient(115deg,rgba(10,67,91,.95),rgba(12,37,59,.95)); margin-bottom:18px;}
.hero-kicker {color:#73d8e8; letter-spacing:2px; font-size:11px; font-weight:700;}
.hero-title {font-family:'Manrope'; font-size:36px; font-weight:800; margin:5px 0 2px; color:#fff;}
.hero-sub {color:#b9d4e2; font-size:14px;}
.metric {background:linear-gradient(145deg,#102d42,#0b2234); border:1px solid #21465c;
border-radius:15px; padding:17px 18px; min-height:105px;}
.metric-label {font-size:11px; color:#9bb9c9; text-transform:uppercase; letter-spacing:1px;}
.metric-value {font-family:'Manrope'; font-size:27px; font-weight:800; color:#f5fbff; margin-top:5px;}
.metric-note {font-size:11px; color:#75d5dd;}
.panel {background:#0d2639; border:1px solid #1d4056; border-radius:16px; padding:18px;}
div.stButton > button {background:linear-gradient(90deg,#08a6b7,#1ccee0); color:#041c2b; border:0;
border-radius:10px; font-weight:700; min-height:43px;}
div.stButton > button:hover {background:#65e4ed; color:#041c2b;}
.stTabs [data-baseweb="tab"] {color:#b7d4e3;}
small, .muted {color:#9bb9c9;}
[data-testid="stDataFrame"] {border:1px solid #24475b; border-radius:10px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource(show_spinner="Training the classification model...")
def train_models(df):
    X = df[FEATURES]
    y = df[LABEL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=14, min_samples_leaf=2,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=220, max_depth=14, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced")
    }
    fitted, metrics = {}, []
    for name, estimator in candidates.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        metrics.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                        "Precision": precision_score(y_test, pred, zero_division=0),
                        "Recall": recall_score(y_test, pred, zero_division=0),
                        "F1-score": f1_score(y_test, pred, zero_division=0)})
    metrics_df = pd.DataFrame(metrics).sort_values("F1-score", ascending=False).reset_index(drop=True)
    best_name = metrics_df.iloc[0]["Model"]
    best = fitted[best_name]
    best_pred = best.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    return best, best_name, metrics_df, cm, len(df), int(y.sum()), int((y == 0).sum())

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.sidebar.markdown("## 💧 AquaSense AI")
st.sidebar.caption("WATER INTELLIGENCE PLATFORM")
page = st.sidebar.radio("NAVIGATION", ["Overview", "AI Prediction", "Batch Analysis", "Model Insights", "About Project"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Model status**")
st.sidebar.success("Classification engine ready")
st.sidebar.caption("Software-only • No sensor required")

st.markdown("""
<div class="hero">
 <div class="hero-kicker">INTELLIGENT WATER ANALYTICS</div>
 <div class="hero-title">AquaSense <span style="color:#68dce8">AI</span></div>
 <div class="hero-sub">Machine-learning based water potability classification & predictive analytics</div>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading water quality data and preparing AI model..."):
    try:
        raw = load_data()
        missing_cols = [c for c in FEATURES + [LABEL] if c not in raw.columns]
        if missing_cols:
            st.error("Dataset is missing expected columns: " + ", ".join(missing_cols))
            st.stop()
        data = raw[FEATURES + [LABEL]].copy()
        data[LABEL] = pd.to_numeric(data[LABEL], errors="coerce")
        data = data.dropna(subset=[LABEL])
        data[LABEL] = data[LABEL].astype(int)
        model, model_name, model_metrics, cm, total_rows, potable_n, nonpotable_n = train_models(data)
    except Exception as e:
        st.error("The sample dataset could not be loaded. Check your internet connection, or upload the dataset after deployment.")
        st.code(str(e))
        st.markdown(f"Dataset source: {DATA_URL}")
        st.stop()

if page == "Overview":
    st.subheader("Overview")
    st.caption("A quick view of the dataset and the trained classification engine.")
    a,b,c,d = st.columns(4)
    with a: metric_card("Samples analysed", f"{total_rows:,}", "Public benchmark dataset")
    with b: metric_card("Potable samples", f"{potable_n:,}", f"{potable_n/total_rows:.1%} of records")
    with c: metric_card("Non-potable samples", f"{nonpotable_n:,}", f"{nonpotable_n/total_rows:.1%} of records")
    with d: metric_card("Selected model", model_name, "Best F1-score in this run")
    st.write("")
    left,right = st.columns([1,1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Potability distribution")
        dist = pd.DataFrame({"Classification":["Non-potable","Potable"],"Samples":[nonpotable_n,potable_n]})
        fig = px.pie(dist, names="Classification", values="Samples", hole=.68,
                     color="Classification", color_discrete_map={"Potable":"#29c9bd","Non-potable":"#f0a35e"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=10,b=10,l=10,r=10), legend=dict(orientation="h",y=-.12))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Model performance")
        view = model_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig2 = px.bar(view, x="Metric", y="Score", color="Model", barmode="group",
                      color_discrete_sequence=["#35c7d0","#6d9ef8","#e5aa68"])
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           yaxis=dict(range=[0,1]), margin=dict(t=10,b=10,l=10,r=10), legend_title="")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("### Dataset snapshot")
    st.dataframe(data.head(8), use_container_width=True, hide_index=True)
    st.caption("Dataset: Water Potability benchmark. Missing feature values are imputed using the training-set median.")

elif page == "AI Prediction":
    st.subheader("Single-sample AI prediction")
    st.caption("Enter laboratory-style parameter values. The model returns a learned classification, not a regulatory certification.")
    defaults = {"ph":7.2, "Hardness":196.0, "Solids":18000.0, "Chloramines":7.0, "Sulfate":330.0,
                "Conductivity":420.0, "Organic_carbon":14.0, "Trihalomethanes":65.0, "Turbidity":3.8}
    labels = {"ph":"pH","Hardness":"Hardness (mg/L)","Solids":"Total dissolved solids (ppm)",
              "Chloramines":"Chloramines (ppm)","Sulfate":"Sulfate (mg/L)","Conductivity":"Conductivity (µS/cm)",
              "Organic_carbon":"Organic carbon (ppm)","Trihalomethanes":"Trihalomethanes (µg/L)","Turbidity":"Turbidity (NTU)"}
    with st.form("prediction_form"):
        cols = st.columns(3)
        values = {}
        for i, feature in enumerate(FEATURES):
            with cols[i % 3]:
                values[feature] = st.number_input(labels[feature], value=float(defaults[feature]), format="%.3f")
        submitted = st.form_submit_button("✨ Analyse water quality", use_container_width=True)
    if submitted:
        sample = pd.DataFrame([values], columns=FEATURES)
        prediction = int(model.predict(sample)[0])
        probability = model.predict_proba(sample)[0]
        confidence = float(probability[prediction])
        st.markdown("---")
        if prediction == 1:
            st.success("AI Classification: POTABLE-LIKE")
            st.markdown("The model classifies this sample with a potable label based on patterns learned from the training dataset.")
        else:
            st.warning("AI Classification: NON-POTABLE-LIKE")
            st.markdown("The model classifies this sample with a non-potable label based on patterns learned from the training dataset.")
        x,y = st.columns(2)
        with x: metric_card("Model confidence", f"{confidence:.1%}", "Classifier probability; not a safety guarantee")
        with y: metric_card("Predicted class", "Potable" if prediction else "Non-potable", model_name)
        st.progress(confidence)
        st.info("Important: This is an educational ML prediction. It cannot establish that water is safe to drink. Use accredited laboratory testing and applicable drinking-water standards for real decisions.")

elif page == "Batch Analysis":
    st.subheader("Batch CSV analysis")
    st.caption("Upload a CSV containing the nine water parameters. The target Potability column is optional.")
    uploaded = st.file_uploader("Upload water quality CSV", type=["csv"])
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
                result["AI_Classification"] = np.where(preds == 1, "Potable-like", "Non-potable-like")
                result["Model_Confidence"] = np.round(probs, 4)
                st.success(f"Successfully analysed {len(result):,} records.")
                p1,p2 = st.columns(2)
                with p1: metric_card("Potable-like", f"{int((preds==1).sum()):,}", "Predicted records")
                with p2: metric_card("Non-potable-like", f"{int((preds==0).sum()):,}", "Predicted records")
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download prediction results", result.to_csv(index=False).encode("utf-8"),
                                   "aquasense_predictions.csv", "text/csv", use_container_width=True)
        except Exception as e:
            st.error(f"Could not process this CSV: {e}")
    else:
        st.markdown("**Required columns:**")
        st.code(", ".join(FEATURES))

elif page == "Model Insights":
    st.subheader("Model evaluation & explainability")
    st.caption("Metrics are computed on a held-out test split (20%) from the benchmark dataset.")
    st.dataframe(model_metrics.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1-score"]}),
                 use_container_width=True, hide_index=True)
    st.markdown("### Confusion matrix — " + model_name)
    cm_fig = px.imshow(cm, text_auto=True, x=["Predicted non-potable","Predicted potable"],
                       y=["Actual non-potable","Actual potable"], color_continuous_scale="Teal",
                       labels=dict(x="Predicted label",y="Actual label",color="Count"))
    cm_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(cm_fig, use_container_width=True)
    st.markdown("### Parameter correlation")
    corr = data[FEATURES + [LABEL]].corr(numeric_only=True)
    heat = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                     zmin=-1,zmax=1,title="Correlation matrix")
    heat.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(heat, use_container_width=True)
    st.info("The benchmark dataset contains class imbalance and missing measurements. Report these limitations alongside model metrics.")

else:
    st.subheader("About AquaSense AI")
    st.markdown("""
    **AquaSense AI** is a software-only prototype for exploring machine-learning approaches to water potability classification.

    **Workflow**
    1. Load a labelled water-quality dataset.
    2. Impute missing feature values using training-set medians.
    3. Split records into training and test subsets.
    4. Train and compare Random Forest, Extra Trees and Logistic Regression.
    5. Select the model with the highest held-out F1-score.
    6. Classify manually entered samples or uploaded CSV records.

    **Input parameters:** pH, hardness, total dissolved solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes and turbidity.

    **Limitations:** Model output reflects associations in the benchmark dataset. The dataset is not a substitute for local water sampling, accredited laboratory analysis or regulatory compliance testing. Confidence is not the probability that water is safe to drink.
    """)
    st.markdown("**Dataset source:** [Water Potability dataset on Hugging Face](https://huggingface.co/datasets/kheejay88/water_potability)")
    st.markdown("**Built with:** Python · Streamlit · Scikit-learn · Pandas · Plotly")
    st.caption("AquaSense AI | Academic demonstration project")
