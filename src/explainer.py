"""
Explainability module for Patient Similarity Explorer.
Provides SHAP, LIME, and counterfactual explanations for clinical similarity.
"""

import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import dice_ml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split


class ExplainabilityEngine:
    """Wraps multiple XAI methods for patient similarity explanations."""

    def __init__(self, df: pd.DataFrame, feature_cols: list[str], target_col: str):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.model = None
        self.shap_explainer = None
        self.shap_values = None
        self.lime_explainer = None
        self.dice_explainer = None

    def train_surrogate_model(self) -> float:
        """
        Train a GradientBoosting surrogate on the atypicality-derived label.
        Returns test accuracy.
        """
        X = self.df[self.feature_cols].values
        y = self.df[self.target_col].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.model = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, random_state=42
        )
        self.model.fit(X_train, y_train)
        accuracy = self.model.score(X_test, y_test)

        self._init_shap(X_train)
        self._init_lime(X_train)
        self._init_dice()

        return accuracy

    def _init_shap(self, X_train: np.ndarray):
        self.shap_explainer = shap.TreeExplainer(self.model)
        X_all = self.df[self.feature_cols].values
        self.shap_values = self.shap_explainer.shap_values(X_all)

    def _init_lime(self, X_train: np.ndarray):
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=self.feature_cols,
            class_names=["Typical", "Atypical"],
            mode="classification",
            discretize_continuous=True,
        )

    def _init_dice(self):
        dice_data = dice_ml.Data(
            dataframe=self.df[self.feature_cols + [self.target_col]],
            continuous_features=[c for c in self.feature_cols if self.df[c].nunique() > 2],
            outcome_name=self.target_col,
        )
        dice_model = dice_ml.Model(model=self.model, backend="sklearn")
        self.dice_explainer = dice_ml.Dice(dice_data, dice_model, method="random")

    # ── Public API ──────────────────────────────────────────────

    def get_shap_explanation(self, patient_idx: int) -> dict:
        """SHAP feature attributions for a specific patient."""
        ev = self.shap_explainer.expected_value
        if isinstance(self.shap_values, list):
            sv = self.shap_values[1][patient_idx]
            bv = ev[1] if hasattr(ev, '__len__') else ev
        else:
            sv = self.shap_values[patient_idx]
            bv = ev[0] if hasattr(ev, '__len__') else ev

        return {
            "feature_names": self.feature_cols,
            "shap_values": sv.tolist(),
            "base_value": float(bv),
            "prediction": int(self.model.predict(
                self.df[self.feature_cols].iloc[[patient_idx]]
            )[0]),
        }

    def get_lime_explanation(self, patient_idx: int, num_features: int = 8) -> dict:
        """LIME explanation for a specific patient."""
        instance = self.df[self.feature_cols].iloc[patient_idx].values
        exp = self.lime_explainer.explain_instance(
            instance, self.model.predict_proba, num_features=num_features
        )
        return {
            "feature_weights": exp.as_list(),
            "prediction_proba": exp.predict_proba.tolist(),
            "intercept": float(exp.intercept[1]),
        }

    def get_counterfactual(
        self, patient_idx: int, desired_class: int = 0, num_cfs: int = 3
    ) -> pd.DataFrame:
        """
        Generate counterfactuals: what would need to change for a different outcome?
        Returns a DataFrame of counterfactual instances, or empty on failure.
        """
        query = self.df[self.feature_cols].iloc[[patient_idx]]
        try:
            cf = self.dice_explainer.generate_counterfactuals(
                query, total_CFs=num_cfs, desired_class=desired_class
            )
            return cf.cf_examples_list[0].final_cfs_df
        except Exception:
            return pd.DataFrame(columns=self.feature_cols + [self.target_col])

    def get_pairwise_explanation(self, idx_a: int, idx_b: int) -> dict:
        """
        Explain why two patients are similar or different.
        Returns feature deltas, per-patient SHAP values, shared drivers, and differentiators.
        """
        row_a = self.df[self.feature_cols].iloc[idx_a]
        row_b = self.df[self.feature_cols].iloc[idx_b]

        deltas = {
            feat: (float(row_a[feat]), float(row_b[feat]), float(abs(row_a[feat] - row_b[feat])))
            for feat in self.feature_cols
        }

        shap_a = self.get_shap_explanation(idx_a)["shap_values"]
        shap_b = self.get_shap_explanation(idx_b)["shap_values"]

        shared, diff = [], []
        for i, feat in enumerate(self.feature_cols):
            if np.sign(shap_a[i]) == np.sign(shap_b[i]):
                shared.append((feat, (shap_a[i] + shap_b[i]) / 2))
            else:
                diff.append((feat, abs(shap_a[i] - shap_b[i])))

        shared.sort(key=lambda x: abs(x[1]), reverse=True)
        diff.sort(key=lambda x: x[1], reverse=True)

        return {
            "feature_deltas": deltas,
            "shap_a": shap_a,
            "shap_b": shap_b,
            "top_shared_drivers": shared[:5],
            "top_differentiators": diff[:5],
        }
