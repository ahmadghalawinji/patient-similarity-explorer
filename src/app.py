import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from src.core import PatientEngine
from src import config
from src.explainer import ExplainabilityEngine
from src.views import (
    render_clinician_view,
    render_patient_view,
    render_lime_vs_shap,
    render_counterfactual_view,
    render_pairwise_explanation,
)

# Initialize Engine
if 'engine' not in st.session_state:
    st.session_state.engine = PatientEngine()
    st.session_state.df, st.session_state.sim_matrix = st.session_state.engine.process_data()

engine = st.session_state.engine
df = st.session_state.df

st.set_page_config(page_title=config.PAGE_TITLE, layout="wide")

def plot_patient_network(G, df):
    """Generates the Plotly figure for the patient similarity graph."""
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = df.loc[edge[0], 'TSNE_X'], df.loc[edge[0], 'TSNE_Y']
        x1, y1 = df.loc[edge[1], 'TSNE_X'], df.loc[edge[1], 'TSNE_Y']
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')

    # Normalize sizes for marker visibility
    min_rep, max_rep = df['Representativeness'].min(), df['Representativeness'].max()
    sizes = config.MARKER_SIZE_RANGE[0] + (config.MARKER_SIZE_RANGE[1] - config.MARKER_SIZE_RANGE[0]) * \
            (df['Representativeness'] - min_rep) / (max_rep - min_rep)

    node_trace = go.Scatter(
        x=df['TSNE_X'], y=df['TSNE_Y'],
        mode='markers',
        hoverinfo='text',
        text=[f"Patient {id}<br>Atypicality: {atyp:.2f}" for id, atyp in zip(df['PatientID'], df['Atypicality'])],
        marker=dict(
            showscale=True,
            colorscale=config.COLORSCALE_ATYPICALITY,
            color=df['Atypicality'],
            size=sizes,
            colorbar=dict(thickness=15, title=dict(text='Atypicality', side='right'), xanchor='left'),
            line_width=1.5
        )
    )

    return go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(
                        title='Patient Similarity Network (t-SNE Projection)',
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=0,l=0,r=0,t=40),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                    )

# --- UI Layout ---
st.title(config.PAGE_TITLE)

with st.sidebar:
    st.header("Graph Controls")
    threshold = st.slider("Similarity Threshold", 0.5, 0.9, 0.7, 0.05)
    if st.button("Regenerate Cohort"):
        st.session_state.engine = PatientEngine()
        st.session_state.df, st.session_state.sim_matrix = st.session_state.engine.process_data()
        st.rerun()

# Build Graph
G = engine.build_graph(threshold=threshold)

col_main, col_detail = st.columns([3, 1])

with col_main:
    st.plotly_chart(plot_patient_network(G, df), width='stretch')
    st.info("Nodes represent patients. Proximity and edges indicate clinical similarity.")

with col_detail:
    st.header("Patient Analysis")
    selected_id = st.selectbox("Select Patient", df['PatientID'].tolist())
    
    if selected_id:
        idx = df[df['PatientID'] == selected_id].index[0]
        patient = df.iloc[idx]
        
        # Clinical Summary
        st.subheader(f"Data for {selected_id}")
        st.write(patient[['Age', 'BMI', 'SystolicBP', 'Cholesterol']].to_frame().T)
        
        # Interpretations
        st.divider()
        st.metric("Representativeness", f"{patient['Representativeness']:.2f}")
        if patient['Representativeness'] > config.REPRESENTATIVENESS_PROTOTYPE_LIMIT:
            st.success("PROTOTYPICAL - Similar to most cases")
            
        st.metric("Atypicality", f"{patient['Atypicality']:.2f}")
        if patient['IsAtypical']:
            st.warning("ATYPICAL - Clinical Outlier")
            
        # Case-Based Reasoning
        st.subheader("Similar Cases")
        similar_df = engine.get_similar_cases(idx)
        st.table(similar_df.style.format({'Similarity': '{:.2f}'}))
        
        if similar_df['Similarity'].mean() > config.STRONG_SIMILARITY_THRESHOLD:
            st.caption("✨ Strong clinical cluster detected.")

# ── XAI Section ──────────────────────────────────────────────────────────────
st.markdown("---")
st.header("AI Transparency & Explainability")

FEATURE_COLS = ['Age', 'BMI', 'SystolicBP', 'Cholesterol',
                'Fever', 'Cough', 'Fatigue', 'ChestPain', 'Nausea']

# Build target + XAI engine once per session (cached in session_state)
if 'xai' not in st.session_state:
    engine.add_classification_target(percentile_threshold=75.0)
    xai = ExplainabilityEngine(
        df=engine.df,
        feature_cols=FEATURE_COLS,
        target_col='is_atypical',
    )
    with st.spinner("Training surrogate model for explanations…"):
        accuracy = xai.train_surrogate_model()
    st.session_state.xai = xai
    st.session_state.xai_accuracy = accuracy
else:
    xai = st.session_state.xai
    accuracy = st.session_state.xai_accuracy

st.caption(f"Surrogate model accuracy: {accuracy:.1%}")

xai_tab1, xai_tab2, xai_tab3 = st.tabs(
    ["Patient Explanation", "Counterfactual Analysis", "Compare Two Patients"]
)

with xai_tab1:
    audience = st.radio(
        "Select explanation audience:",
        ["Healthcare Provider", "Patient"],
        horizontal=True,
    )

    xai_patient = st.selectbox(
        "Select patient to explain:",
        options=engine.df.index.tolist(),
        format_func=lambda x: (
            f"Patient {engine.df.loc[x, 'PatientID']} — "
            f"{'Atypical' if engine.df.loc[x, 'is_atypical'] else 'Typical'}"
        ),
        key="xai_patient_select",
    )

    shap_exp = xai.get_shap_explanation(xai_patient)

    if audience == "Healthcare Provider":
        render_clinician_view(shap_exp, engine.df.loc[xai_patient, 'PatientID'])

        with st.expander("SHAP vs LIME Side-by-Side"):
            with st.spinner("Computing LIME explanation…"):
                lime_exp = xai.get_lime_explanation(xai_patient)
            render_lime_vs_shap(shap_exp, lime_exp)
    else:
        render_patient_view(shap_exp, engine.df.loc[xai_patient, 'PatientID'])

with xai_tab2:
    cf_patient = st.selectbox(
        "Select patient:",
        options=engine.df.index.tolist(),
        format_func=lambda x: f"Patient {engine.df.loc[x, 'PatientID']}",
        key="cf_patient_select",
    )
    desired = 0 if engine.df.loc[cf_patient, 'is_atypical'] else 1
    original_vals = engine.df[FEATURE_COLS].iloc[cf_patient].to_dict()

    if st.button("Generate Counterfactuals"):
        with st.spinner("Generating counterfactuals…"):
            cfs = xai.get_counterfactual(cf_patient, desired_class=desired)
        render_counterfactual_view(original_vals, cfs, FEATURE_COLS)

with xai_tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        patient_a = st.selectbox(
            "Patient A",
            engine.df.index.tolist(),
            format_func=lambda x: f"Patient {engine.df.loc[x, 'PatientID']}",
            key="pair_a",
        )
    with col_b:
        patient_b = st.selectbox(
            "Patient B",
            engine.df.index.tolist(),
            format_func=lambda x: f"Patient {engine.df.loc[x, 'PatientID']}",
            index=1,
            key="pair_b",
        )

    if patient_a != patient_b:
        pair_exp = xai.get_pairwise_explanation(patient_a, patient_b)
        render_pairwise_explanation(
            pair_exp,
            engine.df.loc[patient_a, 'PatientID'],
            engine.df.loc[patient_b, 'PatientID'],
        )
    else:
        st.info("Select two different patients to compare.")
