# Patient Similarity Explorer

An interactive web application demonstrating **interpretable medical AI** through patient embeddings, graph-based similarity analysis, and a full explainability (XAI) layer.

## Overview
This project explores how unsupervised learning can be used to navigate complex patient datasets. By representing patients as nodes in a high-dimensional space (and projecting them to 2D), we can identify:
- **Prototypical Patients**: Individuals who represent the "average" or most common clinical presentations.
- **Atypical Patients/Outliers**: Individuals with unusual combinations of symptoms or clinical markers.

A supervised surrogate model then enables feature-level explanations for every similarity score, making the tool suitable for clinical decision support contexts where transparency is required.

![Interface Screenshot](interface.png)

### Interactive Interface Guide
The explorer provides two main areas:

**Similarity Explorer**
1. **Clinical Network Graph**: Visualizes patients as nodes. Edges represent high cosine similarity (clinical "neighbors"). Prototypical patients form dense clusters, while atypical patients appear as isolated or peripheral nodes.
2. **Cohort Distribution Analysis**: Shows the spread of representativeness and atypicality across the population, highlighting statistical outliers.
3. **Case-Based Reasoning (CBR) Tool**: Select a patient and instantly retrieve their most clinically similar counterparts with similarity scores.

**AI Transparency & Explainability**
4. **Patient Explanation**: Choose between a *Healthcare Provider* view (full SHAP waterfall chart + attribution table, SHAP vs. LIME side-by-side) or a *Patient* view (plain-language summary with traffic-light indicators).
5. **Counterfactual Analysis**: Generates the minimal feature changes that would shift a patient's classification — directly answering "what would need to change for this patient to be considered typical?"
6. **Compare Two Patients**: Highlights shared drivers (why two patients are similar) and key differentiators (where they diverge), using per-feature SHAP attribution.

## Project Structure
```text
├── src/
│   ├── app.py        # Streamlit UI
│   ├── core.py       # ML & data logic engine
│   ├── explainer.py  # XAI engine (SHAP, LIME, DiCE counterfactuals)
│   ├── views.py      # Dual-audience rendering functions
│   └── config.py     # Centralized constants
├── tests/
│   └── test_core.py  # Unit tests
├── requirements.txt
├── run.sh            # One-command startup script
├── REPORT.md         # Detailed technical report
└── README.md
```

## Methodology

**Similarity layer**
- **Similarity Metric**: Cosine Similarity after Standard Scaling.
- **Dimensionality Reduction**: t-SNE with dynamic perplexity adjustment for small cohorts.
- **Graph Construction**: k-Nearest Neighbors (k=5) with thresholded edges.

**Explainability layer**
- **Surrogate Model**: GradientBoosting classifier trained on the atypicality-derived label, used as the explanation target.
- **SHAP**: TreeExplainer decomposes each prediction into per-feature contributions.
- **LIME**: Local linear approximation provides an independent cross-check of SHAP attributions.
- **DiCE**: Generates diverse counterfactual instances with minimal feature perturbations.
- **Dual-audience views**: Clinician view (technical detail) and patient view (plain language).

## How to Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch**:
   ```bash
   ./run.sh
   ```

*Or manually:*
```bash
export PYTHONPATH=$PYTHONPATH:.
streamlit run src/app.py
```

## Development & Testing
```bash
pytest tests/test_core.py
```

## PhD Relevance & Interpretable AI
In medical contexts, black-box models are mistrusted and often unusable in practice. This tool demonstrates two complementary transparency strategies:

- **Case-Based Reasoning (CBR)**: Similar cases let clinicians see how patients with comparable profiles were treated or diagnosed.
- **Feature-Level Explanations (XAI)**: SHAP, LIME, and counterfactuals answer *why* a similarity score was assigned, supporting auditability and patient communication — core requirements in frameworks such as the EU AI Act and clinical AI guidelines from bodies like the DECIDE consortium.
