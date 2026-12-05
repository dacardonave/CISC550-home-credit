"""Credit default risk scoring app.

Run from the project root:  streamlit run app/app.py

Needs the artifacts of python -m src.train, python -m src.evaluate and
python -m src.clustering, and the raw data in data/raw/ (the applicants shown
are taken from the test set, which the model never saw during training).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.config import FIGURES, ID_COL, TARGET            # noqa: E402
from src.data import load_application_train, split_train_test   # noqa: E402
from src.predict import base_log_odds, explain, load_artifacts, score   # noqa: E402
from src.train import INFO_PATH                           # noqa: E402

DAYS_EMPLOYED_PLACEHOLDER = 365243        # pensioners / not employed (see 01_eda)
EDUCATION_LEVELS = ["Lower secondary", "Secondary / secondary special", "Incomplete higher",
                    "Higher education", "Academic degree"]

st.set_page_config(page_title="Credit Default Risk", layout="wide")


# ---------------------------------------------------------------- data & model
@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return load_artifacts()


@st.cache_data(show_spinner="Loading the test applicants...")
def get_test_set():
    _, test_set = split_train_test(load_application_train())
    return test_set


@st.cache_data(show_spinner="Scoring the test applicants...")
def get_test_scores():
    test_set = get_test_set()
    return pd.Series(get_artifacts()["model"].predict_proba(test_set.drop(columns=TARGET))[:, 1],
                     index=test_set[ID_COL].values)


artifacts = get_artifacts()
threshold = artifacts["threshold"]
test_set = get_test_set()
test_scores = get_test_scores()
segment_profile = artifacts["segmenter"]["profile"]
portfolio_rate = test_set[TARGET].mean()


def pick(kind):
    # Choose a random test applicant of the requested kind and remember it
    rng = np.random.default_rng()
    if kind == "approve":
        pool = test_scores[test_scores < threshold].index
    elif kind == "reject":
        pool = test_scores[test_scores >= threshold].index
    else:
        pool = test_scores.index
    st.session_state["applicant_id"] = int(rng.choice(pool))


if "applicant_id" not in st.session_state:
    pick("reject")

# ---------------------------------------------------------------- sidebar
st.sidebar.header("1. Choose an applicant")
st.sidebar.caption("Applicants from the test set: the model never saw them during training.")
st.sidebar.button("Random applicant", on_click=pick, args=("any",), width="stretch")
st.sidebar.button("Random approved applicant", on_click=pick, args=("approve",), width="stretch")
st.sidebar.button("Random rejected applicant", on_click=pick, args=("reject",), width="stretch")
applicant_id = st.sidebar.number_input("Applicant ID (SK_ID_CURR)", value=st.session_state["applicant_id"], step=1)
if applicant_id not in test_scores.index:
    st.sidebar.error("This ID is not in the test set.")
    st.stop()
st.session_state["applicant_id"] = int(applicant_id)

original = test_set[test_set[ID_COL] == applicant_id].copy()
row = original.iloc[0]


def value_or(column, default):
    # Current value of a field, or a default when it is missing
    return default if pd.isna(row[column]) else float(row[column])


st.sidebar.header("2. What if...?")
st.sidebar.caption("Change some fields and see how the risk and the explanation change. "
                   "All other fields keep the applicant's values.")

# Starting value of each editable field (as shown in the widgets)
start = {
    **{f"{c}_known": not pd.isna(row[c]) for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")},
    **{c: round(value_or(c, 0.5), 2) for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")},
    "age": int(-row["DAYS_BIRTH"] / 365),
    "pensioner": bool(row["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER),
    "years_employed": 0.0 if row["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER else round(-value_or("DAYS_EMPLOYED", 0) / 365 * 2) / 2,
    "income": int(row["AMT_INCOME_TOTAL"]),
    "credit": int(row["AMT_CREDIT"]),
    "annuity": int(value_or("AMT_ANNUITY", 25_000)),
    "goods": int(value_or("AMT_GOODS_PRICE", row["AMT_CREDIT"])),
    "education": str(row["NAME_EDUCATION_TYPE"]),
}
with st.sidebar.form("what_if"):
    new = {}
    for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        new[f"{col}_known"] = st.checkbox(f"{col} available", value=start[f"{col}_known"], key=f"{col}_known_{applicant_id}")
        new[col] = st.slider(col, 0.0, 1.0, start[col], 0.01, key=f"{col}_{applicant_id}")
    new["age"] = st.slider("Age (years)", 20, 70, start["age"], key=f"age_{applicant_id}")
    new["pensioner"] = st.checkbox("Pensioner / not employed", value=start["pensioner"], key=f"pens_{applicant_id}")
    new["years_employed"] = st.slider("Years in current job", 0.0, 50.0, start["years_employed"], 0.5, key=f"emp_{applicant_id}")
    new["income"] = st.number_input("Annual income", 1_000, max(10_000_000, start["income"]), start["income"], 5_000, key=f"inc_{applicant_id}")
    new["credit"] = st.number_input("Credit amount", 1_000, max(10_000_000, start["credit"]), start["credit"], 5_000, key=f"cred_{applicant_id}")
    new["annuity"] = st.number_input("Loan annuity", 100, max(1_000_000, start["annuity"]), start["annuity"], 500, key=f"ann_{applicant_id}")
    new["goods"] = st.number_input("Price of the goods", 1_000, max(10_000_000, start["goods"]), start["goods"], 5_000, key=f"goods_{applicant_id}")
    new["education"] = st.selectbox("Education", EDUCATION_LEVELS, index=EDUCATION_LEVELS.index(start["education"]), key=f"edu_{applicant_id}")
    st.form_submit_button("Update score", width="stretch")

# Apply only the fields that were changed to a copy of the raw application row,
# so an unedited applicant is scored exactly as in the test set
changed = {k for k in new if new[k] != start[k]}
applicant = original.copy()
for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
    if {col, f"{col}_known"} & changed:
        applicant[col] = new[col] if new[f"{col}_known"] else np.nan
if "age" in changed:
    applicant["DAYS_BIRTH"] = -new["age"] * 365
if {"pensioner", "years_employed"} & changed:
    applicant["DAYS_EMPLOYED"] = DAYS_EMPLOYED_PLACEHOLDER if new["pensioner"] else -new["years_employed"] * 365
for key, col in [("income", "AMT_INCOME_TOTAL"), ("credit", "AMT_CREDIT"), ("annuity", "AMT_ANNUITY"), ("goods", "AMT_GOODS_PRICE")]:
    if key in changed:
        applicant[col] = new[key]
if "education" in changed:
    applicant["NAME_EDUCATION_TYPE"] = pd.Series([new["education"]], index=applicant.index, dtype=object)
edited = bool(changed)
if edited:
    st.sidebar.info("Edited fields: " + ", ".join(sorted(changed)))

# ---------------------------------------------------------------- main page
st.title("Credit default risk")
tab_score, tab_model = st.tabs(["Score an applicant", "About the model"])

with tab_score:
    result = score(applicant, artifacts).iloc[0]
    p, decision, segment = result["probability"], result["decision"], result["segment"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of default", f"{p:.1%}",
              delta=f"{p - test_scores[applicant_id]:+.1%} vs. original" if edited else None, delta_color="inverse")
    m2.metric("Decision", decision.upper(), help=f"Reject when the probability is at least {threshold:.1%} "
              f"(threshold chosen from costs: a missed defaulter costs {artifacts['cost_ratio']:g} times "
              "a rejected good applicant).")
    with m3:
        st.caption("Segment (K-means, 04_pca_clustering)")
        st.markdown(f"**{segment}**  \nSegment default rate: {segment_profile.loc[segment, 'default_rate']:.1%}")
    if decision == "reject":
        st.error(f"**Reject.** The probability of default ({p:.1%}) is above the threshold of {threshold:.1%}, "
                 f"{p / portfolio_rate:.1f} times the average default rate ({portfolio_rate:.1%}).")
    else:
        st.success(f"**Approve.** The probability of default ({p:.1%}) is below the threshold of {threshold:.1%} "
                   f"(average default rate {portfolio_rate:.1%}).")

    # Where the applicant sits on the probability scale
    fig, ax = plt.subplots(figsize=(12, 0.9))
    ax.axvspan(0, threshold, color="#d8efd8")
    ax.axvspan(threshold, 1, color="#f6d5d5")
    ax.axvline(portfolio_rate, color="grey", ls="--", lw=1)
    ax.text(portfolio_rate, 1.05, "average", ha="center", fontsize=8, color="grey", transform=ax.get_xaxis_transform())
    ax.axvline(threshold, color="black", lw=1)
    ax.text(threshold, 1.05, "threshold", ha="center", fontsize=8, transform=ax.get_xaxis_transform())
    ax.plot(p, 0.5, "v", color="black", markersize=14)
    ax.set(xlim=(0, max(0.6, p + 0.05)), yticks=[], xlabel="Probability of default")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Why this score?")
        st.caption("SHAP contributions of the 10 most influential features for this applicant "
                   "(log-odds; red raises the risk, blue lowers it). They add up, together with all other "
                   "features, from the average applicant to this applicant's score.")
        expl = explain(applicant, artifacts, top=10).iloc[::-1]

        def fmt(v):
            if isinstance(v, (int, float, np.floating)):
                return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
            return str(v)

        labels = [f"{f} = {fmt(v)}" for f, v in zip(expl["feature"], expl["value"])]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(labels, expl["contribution"], color=np.where(expl["contribution"] > 0, "indianred", "steelblue"))
        ax.axvline(0, color="black", lw=0.8)
        ax.set(xlabel="Contribution to the risk (log-odds)")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Average applicant: {1 / (1 + np.exp(-base_log_odds(artifacts))):.1%} -> this applicant: {p:.1%}.")

    with right:
        st.subheader("Applicant")
        shown = applicant.iloc[0]

        def amount(v):
            # Money amount with thousands separator; a few applications have no annuity or goods price
            return "missing" if pd.isna(v) else f"{v:,.0f}"

        annuity_share = shown["AMT_ANNUITY"] / shown["AMT_INCOME_TOTAL"]
        st.table(pd.DataFrame({"value": {
            "Age": f"{-shown['DAYS_BIRTH'] / 365:.0f} years",
            "Employment": "pensioner / not employed" if shown["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER
                          else f"{-shown['DAYS_EMPLOYED'] / 365:.1f} years",
            "Income": amount(shown["AMT_INCOME_TOTAL"]),
            "Credit amount": amount(shown["AMT_CREDIT"]),
            "Annuity": amount(shown["AMT_ANNUITY"]) + ("" if pd.isna(annuity_share) else f" ({annuity_share:.0%} of income)"),
            "Goods price": amount(shown["AMT_GOODS_PRICE"]),
            "Contract type": str(shown["NAME_CONTRACT_TYPE"]),
            "Education": str(shown["NAME_EDUCATION_TYPE"]),
            "External scores (1, 2, 3)": ", ".join("missing" if pd.isna(shown[c]) else f"{shown[c]:.2f}"
                                                  for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")),
        }}))
        st.subheader("Segment")
        st.write(f"**{segment}**: {segment_profile.loc[segment, 'share']:.0%} of applicants, "
                 f"default rate {segment_profile.loc[segment, 'default_rate']:.1%}.")
        with st.expander("Known outcome (test set)"):
            st.write("This applicant **defaulted**." if row[TARGET] == 1 else "This applicant **repaid**.")
            st.caption("Shown only for the demo: a probability is not a certainty. Among applicants scored "
                       "around 10%, about 1 in 10 default.")

with tab_model:
    info = json.loads(INFO_PATH.read_text())
    results = json.loads((ROOT / "reports" / "test_results.json").read_text())
    metrics, decision_stats = results["metrics"], results["decision"]

    st.subheader("Final model")
    st.write(f"LightGBM ({info['params']['n_estimators']:,} trees, learning rate {info['params']['learning_rate']}) "
             f"on {info['n_features']} features built from the application table, trained on "
             f"{info['n_train']:,} applicants. Evaluated once on {results['n_test']:,} held-out applicants.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ROC-AUC (test)", f"{metrics['roc_auc']:.3f}",
              help=f"95% bootstrap CI {metrics['roc_auc_ci95'][0]:.3f} to {metrics['roc_auc_ci95'][1]:.3f}")
    k2.metric("PR-AUC (test)", f"{metrics['pr_auc']:.3f}")
    k3.metric("Lift in top 10%", f"{metrics['lift_top10']:.2f}x")
    k4.metric("Cross-validated ROC-AUC", f"{info['cv']['roc_auc']:.3f}")

    st.subheader(f"Decision rule: reject when probability ≥ {threshold:.1%}")
    d1, d2, d3 = st.columns(3)
    d1.metric("Applications rejected", f"{decision_stats['rejection_rate']:.1%}")
    d2.metric("Defaulters caught", f"{decision_stats['recall']:.1%}")
    d3.metric("Default rate of approved", f"{decision_stats['default_rate_approved']:.1%}",
              delta=f"{decision_stats['default_rate_approved'] - portfolio_rate:+.1%} vs. approving everyone",
              delta_color="inverse")

    g1, g2 = st.columns(2)
    g1.image(str(FIGURES / "05_roc_pr_curves.png"), caption="ROC and precision-recall curves (test set)")
    g2.image(str(FIGURES / "05_calibration.png"), caption="Calibration (test set)")
    g3, g4 = st.columns(2)
    g3.image(str(FIGURES / "05_shap_summary.png"), caption="SHAP: most influential features")
    g4.image(str(FIGURES / "04_segments_default_rate.png"), caption="Default rate by K-means segment")
