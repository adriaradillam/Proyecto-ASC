"""
Baseline Models for EEG Seizure Prediction.
Applications of Soft Computing (ASC).

Contains:
1. L2-regularized Logistic Regression (with train-only StandardScaler inside Pipeline).
   Used for the simple Band-Power baseline (90d) as well as linear biomarker ablations.
2. Analytical Poisson Random Chance Predictor (Schelter et al., 2006; Kuhlmann et al., 2018).

References:
- Kuhlmann et al. (2018), Nat Rev Neurol (DOI: 10.1038/s41582-018-0055-2)
- Schelter et al. (2006), Chaos (DOI: 10.1063/1.2137623)
"""

from typing import Any, Dict

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LogisticRegressionBaseline:
    """
    L2-penalized Logistic Regression with StandardScaler fitted strictly on training data.
    Provides a fair, well-regularized linear baseline for paired comparisons.
    """

    def __init__(self, C: float = 1.0, random_state: int = 42):
        self.C = C
        self.random_state = random_state
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                C=self.C,
                class_weight='balanced',
                max_iter=2000,
                solver='lbfgs',
                random_state=self.random_state
            ))
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionBaseline':
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def count_parameters(self) -> int:
        clf = self.model.named_steps['clf']
        if hasattr(clf, 'coef_'):
            return int(clf.coef_.size + clf.intercept_.size)
        return 0


class RandomChancePredictor:
    """
    Analytical Random Poisson Predictor benchmark (Schelter et al., 2006; Kuhlmann et al., 2018).

    Given a false prediction rate FPR_h (alarms/hour) and seizure occurrence period SOP (min):
        P_chance(at least 1 alarm in SOP) = 1 - exp(-FPR_h * (SOP_min / 60))
    """

    def __init__(self, sop_min: float = 30.0):
        self.sop_min = float(sop_min)
        self.sop_hours = self.sop_min / 60.0

    def analytical_sensitivity(self, fpr_per_hour: float) -> float:
        prob = 1.0 - np.exp(-max(0.0, float(fpr_per_hour)) * self.sop_hours)
        return float(np.clip(prob, 0.0, 1.0))

    def evaluate_significance(
        self,
        observed_sensitivity: float,
        observed_fpr_per_hour: float,
        n_seizures: int,
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """Exact one-sided binomial test against the analytical Poisson chance level."""
        p_chance = self.analytical_sensitivity(observed_fpr_per_hour)
        k_success = int(round(observed_sensitivity * n_seizures))

        if n_seizures <= 0:
            return {
                "p_chance": p_chance,
                "observed_sensitivity": observed_sensitivity,
                "k_success": 0,
                "n_seizures": 0,
                "p_value": 1.0,
                "is_significant": False,
                "alpha": alpha,
            }

        test_res = binomtest(k_success, n_seizures, p_chance, alternative='greater')
        return {
            "p_chance": float(p_chance),
            "observed_sensitivity": float(observed_sensitivity),
            "k_success": k_success,
            "n_seizures": int(n_seizures),
            "p_value": float(test_res.pvalue),
            "is_significant": bool(test_res.pvalue < alpha),
            "alpha": float(alpha),
        }
