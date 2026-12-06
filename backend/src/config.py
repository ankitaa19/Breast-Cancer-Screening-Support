"""Central configuration: paths, seeds and clinical constants."""
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "data"
REPORTS_DIR = BACKEND_DIR / "reports"
FIGURES_DIR = BACKEND_DIR / "figures"
NOTEBOOKS_DIR = BACKEND_DIR / "notebooks"

SEED = 42
TARGET_RECALL = 0.98          # assignment requirement (malignant recall)
HIGH_CORR = 0.90              # |r| at/above which two features are "highly correlated"
CV_FOLDS = 5
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20

MODEL_KEYS = ["logistic_regression", "svm", "decision_tree"]
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine (RBF)",
    "decision_tree": "Decision Tree",
}
STRATEGIES = ["none", "filter", "embedded"]
STRATEGY_NAMES = {
    "none": "All 30 features (baseline)",
    "filter": "Filter: correlation-based",
    "embedded": "Embedded: L1 logistic regression",
}

# Class coding used EVERYWHERE in this project: malignant = 1 (positive), benign = 0.
# (scikit-learn's own coding is the opposite: malignant = 0, benign = 1.)
MALIGNANT, BENIGN = 1, 0

DISCLAIMER = (
    "OncoScreen AI is an educational research prototype. It does not diagnose cancer, "
    "has no regulatory approval or clinical validation, and must never replace a "
    "pathologist's judgement."
)
