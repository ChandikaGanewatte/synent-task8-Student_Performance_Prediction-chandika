"""Student Grade Predictor: Streamlit app for Synent Internship Task 8 (ML model)."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="wide")

_HERE = Path(__file__).resolve().parent
# look for data/ next to app.py, or one folder up (e.g. project/app/app.py + project/data/)
DATA_DIR = next((d for d in (_HERE / "data", _HERE.parent / "data") if d.exists()), _HERE / "data")
DATA = DATA_DIR / "student-mat.csv"

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home address (U = urban, R = rural)",
    "famsize": "Family size (LE3 ≤ 3, GT3 > 3)", "Pstatus": "Parents living (T = together, A = apart)",
    "Medu": "Mother's education (0–4)", "Fedu": "Father's education (0–4)", "Mjob": "Mother's job",
    "Fjob": "Father's job", "reason": "Reason for choosing the school", "guardian": "Guardian",
    "traveltime": "Travel time to school (1 = <15 min … 4 = >1 h)", "studytime": "Weekly study time (1 = <2 h … 4 = >10 h)",
    "failures": "Past class failures", "schoolsup": "Extra school support", "famsup": "Family educational support",
    "paid": "Paid extra classes", "activities": "Extracurricular activities", "nursery": "Attended nursery",
    "higher": "Wants higher education", "internet": "Internet at home", "romantic": "In a relationship",
    "famrel": "Family relationship quality (1–5)", "freetime": "Free time after school (1–5)",
    "goout": "Going out with friends (1–5)", "Dalc": "Workday alcohol use (1–5)", "Walc": "Weekend alcohol use (1–5)",
    "health": "Current health (1–5)", "absences": "School absences", "G1": "First-period grade (0–20)",
    "G2": "Second-period grade (0–20)",
}
KEY = ["G1", "G2", "failures", "absences", "studytime", "higher"]

# Test-set results from the notebook (79 students)
RESULTS = pd.DataFrame({
    "Model": ["Baseline: predict the mean", "Baseline: G3 = G2", "Linear Regression", "Decision Tree (tuned)",
              "Random Forest (tuned)"],
    "RMSE": [4.55, 2.07, 2.35, 2.47, 1.97],
    "R²": [None, 0.79, 0.73, 0.70, 0.81],
    "Within ±2 points": ["-", "94.9%", "75.9%", "84.8%", "88.6%"],
})


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA, sep=";")


@st.cache_resource
def train(early_warning: bool):
    """Fit the Random Forest on all 395 students (fast, and avoids pickle/version problems)."""
    df = load_data()
    X = pd.get_dummies(df.drop(columns="G3"), drop_first=True)
    if early_warning:
        X = X.drop(columns=["G1", "G2"])
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X, df["G3"])
    return model, X.columns.tolist()


def widget(col: str, df: pd.DataFrame, key: str):
    label = LABELS.get(col, col)
    s = df[col]
    if s.dtype == object or str(s.dtype).startswith("str"):
        opts = sorted(s.unique())
        return st.selectbox(label, opts, index=opts.index(s.mode()[0]), key=key)
    lo, hi, med = int(s.min()), int(s.max()), int(s.median())
    if col in ("G1", "G2", "age", "absences"):
        return st.slider(label, lo, hi, med, key=key)
    return st.select_slider(label, options=list(range(lo, hi + 1)), value=med, key=key)


df = load_data()

st.title("🎓 Student Grade Predictor")
st.caption("Synent Internship Task 8 · Random Forest trained on the UCI Student Performance (maths) data · "
           "by Chandika Ganewatte")

tab_pred, tab_model, tab_about = st.tabs(["🔮 Predict", "📊 Model insights", "ℹ️ About"])

# ---------------------------------------------------------------- predict
with tab_pred:
    early = st.toggle("Early-warning mode: I don't have G1 / G2 grades yet", value=False,
                      help="Uses only background and behaviour data. Much less accurate.")
    model, cols = train(early)

    features = [c for c in df.columns if c != "G3" and not (early and c in ("G1", "G2"))]
    key_feats = [c for c in KEY if c in features]
    other = [c for c in features if c not in key_feats]

    st.subheader("Student details")
    values = {}
    kc = st.columns(3)
    for i, c in enumerate(key_feats):
        with kc[i % 3]:
            values[c] = widget(c, df, f"k_{c}_{early}")
    with st.expander("More details (defaults are the typical student)"):
        oc = st.columns(3)
        for i, c in enumerate(other):
            with oc[i % 3]:
                values[c] = widget(c, df, f"o_{c}_{early}")

    row = pd.get_dummies(pd.DataFrame([values])).reindex(columns=cols, fill_value=0)
    pred = float(np.clip(model.predict(row)[0], 0, 20))
    err = 3.9 if early else 2.0

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted final grade (G3)", f"{pred:.1f} / 20")
    r2.metric("Status", "✅ Likely to pass" if pred >= 10 else "⚠️ At risk (below 10)")
    r3.metric("Typical error", f"± {err:.1f} points")
    st.progress(min(pred / 20, 1.0))
    if not early:
        st.caption(f"For comparison, the simple rule 'final = second-period grade' gives {values['G2']}. "
                   "On the test data this rule was nearly as accurate as the model.")
    else:
        st.warning("Without previous grades the model explains only about 27% of the variation in final grades. "
                   "Treat this as a rough screening signal, not a forecast.")

# ---------------------------------------------------------------- model insights
with tab_model:
    st.subheader("What drives the prediction?")
    model_i, cols_i = train(early)
    imp = pd.Series(model_i.feature_importances_, index=cols_i).sort_values(ascending=False).head(10)
    imp = imp.rename_axis("feature").reset_index(name="importance").sort_values("importance")
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                           title="Top 10 features (Random Forest importance)"), width="stretch")
    st.subheader("Model comparison (notebook test set, 79 students)")
    st.dataframe(RESULTS, hide_index=True, width="stretch")
    st.info("**Honest caveat:** all 38 students with a final grade of 0 also have 0 absences, so 'absences' partly acts "
            "as a data-recording artifact rather than a true cause. Previous grades (G1, G2) dominate the prediction.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(
        """
**Data:** UCI *Student Performance* (Cortez & Silva, 2008), Mathematics course, 395 students from two
Portuguese schools. **Target:** final grade `G3` (0–20).

**Model:** Random Forest (200 trees) on 41 encoded features. The notebook reports RMSE 1.97, R² 0.81 and 88.6% of
predictions within ±2 points on a held-out test set. This app refits the model on all students when it starts.

**Use responsibly:** it is a screening aid for spotting students who may need support. It should not be used
for high-stakes decisions about individual students.
"""
    )
    st.dataframe(df.head(20), width="stretch")
