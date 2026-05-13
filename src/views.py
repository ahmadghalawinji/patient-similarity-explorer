"""
Dual-audience explanation views for clinicians and patients.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np


PLAIN_NAMES = {
    "Age": "your age",
    "BMI": "your body mass index (weight relative to height)",
    "SystolicBP": "your blood pressure",
    "Cholesterol": "your cholesterol level",
    "Fever": "whether you have a fever",
    "Cough": "whether you have a cough",
    "Fatigue": "your fatigue level",
    "ChestPain": "chest pain symptoms",
    "Nausea": "nausea symptoms",
}


def render_clinician_view(explanation: dict, patient_id):
    """Detailed technical view for healthcare providers with SHAP bar chart and table."""
    st.subheader(f"Clinical Explanation — Patient {patient_id}")

    features = explanation["feature_names"]
    shap_vals = explanation["shap_values"]

    sorted_idx = np.argsort(np.abs(shap_vals))[::-1]

    fig = go.Figure(go.Bar(
        x=[shap_vals[i] for i in sorted_idx],
        y=[features[i] for i in sorted_idx],
        orientation="h",
        marker_color=["#e74c3c" if shap_vals[i] > 0 else "#3498db" for i in sorted_idx],
    ))
    fig.update_layout(
        title="Feature Attributions (SHAP Values)",
        xaxis_title="Impact on Atypicality Score",
        yaxis_title="Clinical Feature",
        height=400,
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Detailed Attribution Table"):
        attr_df = pd.DataFrame({
            "Feature": [features[i] for i in sorted_idx],
            "SHAP Value": [round(shap_vals[i], 4) for i in sorted_idx],
            "Direction": ["Atypical" if shap_vals[i] > 0 else "Typical" for i in sorted_idx],
        })
        st.dataframe(attr_df, use_container_width=True)


def render_patient_view(explanation: dict, patient_id):
    """Simplified plain-language view for patients with traffic-light indicators."""
    st.subheader(f"Your Health Profile Summary — Patient {patient_id}")

    features = explanation["feature_names"]
    shap_vals = explanation["shap_values"]
    prediction = explanation["prediction"]

    if prediction == 0:
        st.success(
            "Your health profile is **typical** — it matches common patterns "
            "in similar patient groups."
        )
    else:
        st.warning(
            "Your health profile has some **unusual patterns** — this doesn't mean "
            "something is wrong, but your doctor may want to look more closely at "
            "certain areas."
        )

    st.markdown("### What's driving this assessment?")

    sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:3]
    for idx in sorted_idx:
        feat = features[idx]
        val = shap_vals[idx]
        plain = PLAIN_NAMES.get(feat, feat)
        direction = "stands out as unusual" if val > 0 else "is within normal range"
        icon = "🔴" if val > 0 else "🟢"
        st.markdown(f"{icon} **{plain.capitalize()}** {direction}")


def render_lime_vs_shap(shap_exp: dict, lime_exp: dict):
    """Side-by-side SHAP vs LIME comparison panel."""
    st.subheader("SHAP vs LIME Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**SHAP Attributions**")
        shap_df = pd.DataFrame({
            "Feature": shap_exp["feature_names"],
            "Value": [round(v, 4) for v in shap_exp["shap_values"]],
        }).sort_values("Value", key=abs, ascending=False).head(8)
        st.dataframe(shap_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("**LIME Feature Weights**")
        lime_df = pd.DataFrame(lime_exp["feature_weights"], columns=["Feature", "Weight"])
        lime_df["Weight"] = lime_df["Weight"].round(4)
        lime_df = lime_df.sort_values("Weight", key=abs, ascending=False)
        st.dataframe(lime_df, use_container_width=True, hide_index=True)


def render_counterfactual_view(original: dict, counterfactuals: pd.DataFrame, feature_cols: list):
    """Show minimal feature changes that would flip the patient's classification."""
    st.subheader("What-If Analysis")
    st.markdown(
        "These are the **smallest changes** that would shift the patient's classification. "
        "This helps clinicians understand decision boundaries."
    )

    if counterfactuals.empty:
        st.info("No counterfactuals could be generated for this patient.")
        return

    for i, (_, cf_row) in enumerate(counterfactuals.iterrows()):
        with st.expander(f"Counterfactual Scenario {i + 1}"):
            changes = []
            for col in feature_cols:
                orig_val = original.get(col)
                cf_val = cf_row[col]
                if orig_val is not None and abs(float(orig_val) - float(cf_val)) > 0.01:
                    changes.append({
                        "Feature": col,
                        "Current Value": round(float(orig_val), 2),
                        "Required Value": round(float(cf_val), 2),
                        "Change": round(float(cf_val) - float(orig_val), 2),
                    })
            if changes:
                st.dataframe(pd.DataFrame(changes), use_container_width=True, hide_index=True)
            else:
                st.write("Minimal changes needed.")


def render_pairwise_explanation(pair_exp: dict, id_a, id_b):
    """Explain why two patients are similar or different."""
    st.subheader(f"Similarity Explanation: Patient {id_a} vs Patient {id_b}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Shared Drivers** (why they're similar)")
        for feat, val in pair_exp["top_shared_drivers"]:
            icon = "🔴" if val > 0 else "🟢"
            st.markdown(f"{icon} {feat}: avg impact = {val:.3f}")

    with col2:
        st.markdown("**Key Differences**")
        for feat, val in pair_exp["top_differentiators"]:
            st.markdown(f"🔶 {feat}: divergence = {val:.3f}")
