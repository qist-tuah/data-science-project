"""Baseline classifiers for clip-level features (MFCC / LFCC).

Every model is a scikit-learn Pipeline: StandardScaler -> classifier.
Scores always follow the same convention: higher score = more likely spoof (fake).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config


class GMMBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Two Gaussian mixture models, one per class (classic ASVspoof-style baseline).

    score = log-likelihood under the spoof GMM - log-likelihood under the bonafide GMM
    """

    def __init__(self, n_components=16, covariance_type="diag", reg_covar=1e-3,
                 max_iter=200, random_state=config.RANDOM_SEED):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.random_state = random_state

    def _gmm(self):
        return GaussianMixture(n_components=self.n_components, covariance_type=self.covariance_type,
                               reg_covar=self.reg_covar, max_iter=self.max_iter,
                               random_state=self.random_state)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.gmm_bonafide_ = self._gmm().fit(X[y == 0])
        self.gmm_spoof_ = self._gmm().fit(X[y == 1])
        return self

    def decision_function(self, X):
        X = np.asarray(X)
        return self.gmm_spoof_.score_samples(X) - self.gmm_bonafide_.score_samples(X)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "linsvm": "Linear SVM",
    "gmm": "GMM (2-class)",
    "hgb": "Gradient Boosting",
}


def build_model(name: str, params: dict | None = None, n_jobs: int | None = None) -> Pipeline:
    """Create a fresh (unfitted) model pipeline."""
    params = dict(params or {})
    seed = config.RANDOM_SEED
    if name == "logreg":
        clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed, **params)
    elif name == "linsvm":
        clf = LinearSVC(class_weight="balanced", max_iter=10000, dual="auto", random_state=seed, **params)
    elif name == "gmm":
        clf = GMMBinaryClassifier(random_state=seed, **params)
    elif name == "hgb":
        clf = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                             random_state=seed, **params)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def spoof_score(model, X) -> np.ndarray:
    """Continuous score, higher = more likely spoof."""
    return np.asarray(model.decision_function(X), dtype=float).ravel()
