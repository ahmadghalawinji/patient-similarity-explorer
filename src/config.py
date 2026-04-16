# Clinical and UI Configuration
import numpy as np

# Data Ranges
AGE_RANGE = (20, 85)
BMI_RANGE = (16, 45)
SYSTOLIC_BP_RANGE = (90, 200)
CHOLESTEROL_RANGE = (120, 350)
SYMPTOMS = ['Fever', 'Cough', 'Fatigue', 'ChestPain', 'Nausea']

# ML Settings
DEFAULT_K_NEIGHBORS = 5
TSNE_PERPLEXITY = 10
RANDOM_SEED = 42

# Clinical Thresholds
REPRESENTATIVENESS_PROTOTYPE_LIMIT = 0.4
ATYPICALITY_OUTLIER_PERCENTILE = 90
STRONG_SIMILARITY_THRESHOLD = 0.75

# UI Settings
MARKER_SIZE_RANGE = (8, 40)
COLORSCALE_ATYPICALITY = 'RdYlGn_r'  # Red for atypical, Green for typical
PAGE_TITLE = "Patient Similarity Explorer | Medical AI"
