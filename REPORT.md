# Technical Report: Patient Similarity Explorer
## Interpretable Medical AI via Patient Embeddings & Graph Theory

### 1. Executive Summary
The **Patient Similarity Explorer** is a clinical decision support prototype designed to demonstrate how unsupervised machine learning can provide interpretable insights into patient populations. By leveraging patient embeddings and graph-based visualization, the tool allows clinicians to identify "prototypical" cases for standard care pathways and "atypical" outliers that may require specialized intervention.

### 2. Clinical Data Engineering
The application simulates a cohort of 100 patients with a mix of continuous and categorical clinical features:
- **Biometrics**: Age, Body Mass Index (BMI).
- **Vitals/Labs**: Systolic Blood Pressure, Cholesterol levels.
- **Symptom Profile**: Binary markers for Fever, Cough, Fatigue, Chest Pain, and Nausea.

#### Data Normalization
To ensure that features with different scales (e.g., Cholesterol vs. Binary symptoms) contribute equally to the similarity calculation, the engine employs **Standard Scaling**:
$$z = \frac{x - \mu}{\sigma}$$

### 3. Core Algorithms & Metrics
The "Interpretability" of this AI demo stems from two primary metrics calculated by the `PatientEngine`:

#### A. Cosine Similarity
Rather than using Euclidean distance, which is sensitive to magnitude, we use **Cosine Similarity** to measure the angular alignment of patient feature vectors:
$$\text{similarity} = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$

#### B. Representativeness & Atypicality
- **Representativeness**: Calculated as the mean similarity of a patient to the entire population. A high score indicates a "Prototype" patient.
- **Atypicality**: Defined as $1 - \text{Representativeness}$. Patients in the 90th percentile of this score are flagged as "Clinical Outliers."

### 4. Visual Analytics & Graph Theory
The interface utilizes two powerful dimensionality reduction and networking techniques:

1.  **t-SNE (t-Distributed Stochastic Neighbor Embedding)**: Projects high-dimensional patient data into a 2D space while preserving local clusters. The engine dynamically adjusts perplexity based on cohort size to prevent mathematical instability.
2.  **k-Nearest Neighbors (k-NN) Graph**: A network is constructed where edges represent strong clinical similarities (default threshold > 0.7). This allows for **Case-Based Reasoning (CBR)**, where a clinician can explore "neighboring" patients to see historical outcomes for similar profiles.

### 5. System Architecture
Following professional software engineering standards, the project is divided into specialized modules:
- **`config.py`**: Centralized source of truth for clinical ranges, ML hyperparameters, and UI theme constants.
- **`core.py`**: A robust, object-oriented ML engine (`PatientEngine`) that handles data generation, matrix operations, and graph construction.
- **`app.py`**: A reactive Streamlit interface that manages state and renders interactive Plotly visualizations.

### 6. User Interface Preview
The interface is designed for high-signal clinical use, featuring a searchable patient database, interactive similarity networks, and automated clinical explanations.

![Project Interface](interface.png)
*Note: Place your exported screenshot as `interface.png` in the project root.*

### 7. Portfolio Significance
This project demonstrates expertise in:
- **Unsupervised Learning**: Implementing t-SNE and clustering logic without labeled data.
- **Interpretable AI (XAI)**: Moving beyond "black-box" predictions to show *why* a patient is unique via comparative metrics.
- **Software Craftsmanship**: Utilizing modular design, unit testing (`pytest`), and type-hinting in a Python environment.
- **Domain Expertise**: Applying data science specifically to medical informatics and clinical decision support systems.
