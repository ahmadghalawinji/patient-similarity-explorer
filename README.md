# Patient Similarity Explorer

An interactive web application demonstrating **interpretable medical AI** through patient embeddings and graph-based similarity analysis.

## Overview
This project explores how unsupervised learning can be used to navigate complex patient datasets. By representing patients as nodes in a high-dimensional space (and projecting them to 2D), we can identify:
- **Prototypical Patients**: Individuals who represent the "average" or most common clinical presentations.
- **Atypical Patients/Outliers**: Individuals with unusual combinations of symptoms or clinical markers.

![Interface Screenshot](interface.png)

### Interactive Interface Guide
The explorer provides three primary lenses into the patient data:
1.  **Clinical Network Graph**: Visualizes patients as nodes. Edges represent high cosine similarity (clinical "neighbors"). Prototypical patients form dense clusters, while atypical patients appear as isolated or peripheral nodes.
2.  **Cohort Distribution Analysis**: Shows the spread of representativeness and atypicality across the population, highlighting statistical outliers.
3.  **Case-Based Reasoning (CBR) Tool**: Allows you to select a specific patient and instantly retrieve their most clinically similar counterparts, along with a similarity score.

## Project Structure
This project follows professional software engineering standards with a modular architecture:
```text
├── src/
│   ├── app.py      # Streamlit UI
│   ├── core.py     # ML & Data Logic Engine
│   └── config.py   # Centralized Constants
├── tests/
│   └── test_core.py # Unit tests
├── requirements.txt
├── run.sh          # One-command startup script
├── REPORT.md       # Detailed technical report
└── README.md
```

## Methodology
- **Similarity Metric**: Cosine Similarity after Standard Scaling.
- **Dimensionality Reduction**: t-SNE with dynamic perplexity adjustment for small cohorts.
- **Graph Construction**: k-Nearest Neighbors (k=5) with thresholded edges.

## How to Run
The easiest way to run the project is using the provided startup script, which handles environment setup and runs logic tests:

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Launch with one command**:
    ```bash
    ./run.sh
    ```

*Alternatively, manually set your path and run:*
```bash
export PYTHONPATH=$PYTHONPATH:.
streamlit run src/app.py
```

## Development & Testing
To ensure the integrity of the clinical metrics and ML logic, you can manually run the unit tests:
```bash
pytest tests/test_core.py
```

## PhD Relevance & Interpretable AI
In medical contexts, "black-box" models are often mistrusted. This tool demonstrates **Case-Based Reasoning (CBR)**:
- It provides "Similar Cases," allowing clinicians to see how patients with similar profiles were treated or diagnosed.
- It highlights outliers who might require specialized attention or represent rare disease variants.
