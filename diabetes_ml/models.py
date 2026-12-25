"""Model-specific preprocessing and compact CV search spaces."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from diabetes_ml.data import SEED, mark_missing_zero


def make_pipeline(estimator, scale: bool) -> Pipeline:
    # The median and scaling parameters are fitted afresh inside every CV fold.
    return Pipeline([
        ("missing", FunctionTransformer(mark_missing_zero, validate=False)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", estimator),
    ])


def model_specs(seed: int = SEED):
    """Seven original algorithms plus a trivial reference baseline."""
    return {
        "Dummy (most frequent)": (make_pipeline(DummyClassifier(strategy="most_frequent"), False), {}),
        "Logistic Regression": (make_pipeline(LogisticRegression(max_iter=3000, random_state=seed), True),
            {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
        "SVM (RBF)": (make_pipeline(SVC(kernel="rbf", random_state=seed), True),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01],
             "model__class_weight": [None, "balanced"]}),
        "Random Forest": (make_pipeline(RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=1), False),
            {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 4],
             "model__class_weight": [None, "balanced"]}),
        "Gradient Boosting": (make_pipeline(GradientBoostingClassifier(random_state=seed), False),
            {"model__n_estimators": [50, 100], "model__max_depth": [1, 2, 3],
             "model__learning_rate": [0.05, 0.1]}),
        "K-Nearest Neighbors": (make_pipeline(KNeighborsClassifier(), True),
            {"model__n_neighbors": [5, 11, 21], "model__weights": ["uniform", "distance"]}),
        "Gaussian Naive Bayes": (make_pipeline(GaussianNB(), True),
            {"model__var_smoothing": [1e-11, 1e-9, 1e-7]}),
        "Decision Tree": (make_pipeline(DecisionTreeClassifier(random_state=seed), False),
            {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [4, 10],
             "model__class_weight": [None, "balanced"]}),
    }
