import pandas as pd
import numpy as np
import networkx as nx
from typing import Tuple, List, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from src import config

class PatientEngine:
    """Core logic engine for patient similarity, embeddings, and network analysis."""

    def __init__(self, n_patients: int = 100):
        self.n_patients = n_patients
        self.df: pd.DataFrame = self._generate_synthetic_data()
        self.sim_matrix: np.ndarray = np.array([])
        self.X_scaled: np.ndarray = np.array([])

    def _generate_synthetic_data(self) -> pd.DataFrame:
        """Generates synthetic patient cohort data based on config ranges."""
        np.random.seed(config.RANDOM_SEED)
        data = {
            'PatientID': [f"P-{i:03d}" for i in range(self.n_patients)],
            'Age': np.random.randint(*config.AGE_RANGE, self.n_patients),
            'BMI': np.random.uniform(*config.BMI_RANGE, self.n_patients),
            'SystolicBP': np.random.randint(*config.SYSTOLIC_BP_RANGE, self.n_patients),
            'Cholesterol': np.random.randint(*config.CHOLESTEROL_RANGE, self.n_patients),
        }
        # Add binary symptoms
        for symptom in config.SYMPTOMS:
            data[symptom] = np.random.randint(0, 2, self.n_patients)
        
        return pd.DataFrame(data)

    def process_data(self, threshold: float = 0.7) -> Tuple[pd.DataFrame, np.ndarray]:
        """Performs normalization, calculates metrics, and generates embeddings."""
        features = [col for col in self.df.columns if col != 'PatientID']
        X = self.df[features].values
        
        # Preprocessing
        scaler = StandardScaler()
        self.X_scaled = scaler.fit_transform(X)
        
        # Similarity Analysis
        self.sim_matrix = cosine_similarity(self.X_scaled)
        
        # Clinical Metrics
        self.df['Representativeness'] = np.mean(self.sim_matrix, axis=1)
        self.df['Atypicality'] = 1 - self.df['Representativeness']
        
        # Atypicality Outliers
        atyp_thresh = np.percentile(self.df['Atypicality'], config.ATYPICALITY_OUTLIER_PERCENTILE)
        self.df['IsAtypical'] = self.df['Atypicality'] >= atyp_thresh

        # Embeddings (t-SNE)
        perplexity = min(config.TSNE_PERPLEXITY, len(self.df) - 1)
        tsne = TSNE(
            n_components=2, 
            perplexity=perplexity, 
            random_state=config.RANDOM_SEED
        )
        embeddings = tsne.fit_transform(self.X_scaled)
        self.df['TSNE_X'] = embeddings[:, 0]
        self.df['TSNE_Y'] = embeddings[:, 1]
        
        return self.df, self.sim_matrix

    def build_graph(self, threshold: float, k: int = config.DEFAULT_K_NEIGHBORS) -> nx.Graph:
        """Constructs a network based on clinical similarity."""
        G = nx.Graph()
        n = len(self.df)
        
        for i in range(n):
            G.add_node(i, 
                       id=self.df.loc[i, 'PatientID'], 
                       atypicality=self.df.loc[i, 'Atypicality'],
                       repr=self.df.loc[i, 'Representativeness'])
            
            # Connect to top K nearest neighbors with similarity > threshold
            sim_scores = self.sim_matrix[i]
            indices = np.argsort(sim_scores)[::-1][1:k+1] # Skip self
            
            for idx in indices:
                if sim_scores[idx] >= threshold:
                    G.add_edge(i, idx, weight=sim_scores[idx])
        return G

    def add_classification_target(self, percentile_threshold: float = 75.0) -> pd.DataFrame:
        """
        Create a binary target column from atypicality scores.
        Patients above the threshold percentile are labeled atypical (1).
        Enables supervised XAI methods (SHAP, LIME, DiCE).
        """
        threshold = np.percentile(self.df['Atypicality'], percentile_threshold)
        self.df['is_atypical'] = (self.df['Atypicality'] >= threshold).astype(int)
        return self.df

    def get_similar_cases(self, patient_idx: int, k: int = 5) -> pd.DataFrame:
        """Retrieves the top K clinically similar patients."""
        sim_scores = self.sim_matrix[patient_idx]
        top_k_indices = np.argsort(sim_scores)[::-1][1:k+1]
        
        neighbors = self.df.iloc[top_k_indices].copy()
        neighbors['Similarity'] = sim_scores[top_k_indices]
        return neighbors[['PatientID', 'Similarity']]
