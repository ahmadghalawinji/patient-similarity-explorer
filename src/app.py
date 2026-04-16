import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from src.core import PatientEngine
from src import config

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
