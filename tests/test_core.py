import pytest
import pandas as pd
import numpy as np
from src.core import PatientEngine

def test_engine_data_generation():
    engine = PatientEngine(n_patients=50)
    assert len(engine.df) == 50
    assert 'PatientID' in engine.df.columns
    assert 'Age' in engine.df.columns

def test_engine_processing():
    engine = PatientEngine(n_patients=20)
    df, sim_matrix = engine.process_data()
    
    assert 'TSNE_X' in df.columns
    assert 'Representativeness' in df.columns
    assert sim_matrix.shape == (20, 20)
    # Self-similarity should be 1.0
    assert np.allclose(np.diag(sim_matrix), 1.0)

def test_similar_cases():
    engine = PatientEngine(n_patients=10)
    engine.process_data()
    similar = engine.get_similar_cases(0, k=3)
    
    assert len(similar) == 3
    assert 'Similarity' in similar.columns
