"""Fast tests that run without distributing the original dataset."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from diabetes_ml.data import FEATURES, ZERO_MISSING, load_dataset, mark_missing_zero, split_dataset
from diabetes_ml.models import make_pipeline, model_specs
from diabetes_ml.evaluate import decision_scores


def sample_data(n=40):
    rng = np.random.default_rng(19)
    X = pd.DataFrame(rng.uniform(2.0, 90.0, size=(n, len(FEATURES))), columns=FEATURES)
    X["Pregnancies"] = rng.integers(0, 8, size=n)
    X.loc[0, ZERO_MISSING] = 0
    X.loc[1, "Pregnancies"] = 0
    return X, pd.Series(np.arange(n) % 2, name="Outcome")


class DataTests(unittest.TestCase):
    def test_zero_conversion_preserves_valid_zero(self):
        X, _ = sample_data()
        out = mark_missing_zero(X)
        self.assertTrue(out.loc[0, ZERO_MISSING].isna().all())
        self.assertEqual(out.loc[1, "Pregnancies"], 0)
        self.assertEqual(X.loc[0, "Glucose"], 0)

    def test_schema_roundtrip(self):
        X, y = sample_data()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            X.assign(Outcome=y).to_csv(path, index=False)
            x2, y2 = load_dataset(path)
            self.assertEqual(list(x2.columns), FEATURES)
            pd.testing.assert_series_equal(y2, y)
            np.testing.assert_allclose(x2, X)

    def test_invalid_target_is_rejected(self):
        X, y = sample_data()
        y.iloc[0] = 2
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            X.assign(Outcome=y).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_duplicate_features_rejected(self):
        X, y = sample_data()
        X.iloc[1] = X.iloc[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.csv"
            X.assign(Outcome=y).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_stratified_split_disjoint_and_reproducible(self):
        X, y = sample_data()
        a, b, ya, yb = split_dataset(X, y)
        self.assertEqual(len(b), 8)
        self.assertTrue(set(a.index).isdisjoint(b.index))
        self.assertEqual(ya.mean(), .5)
        self.assertEqual(yb.mean(), .5)
        pd.testing.assert_index_equal(b.index, split_dataset(X, y)[1].index)


class PipelineTests(unittest.TestCase):
    def test_medians_fit_only_training_rows(self):
        X, y = sample_data()
        X_train, X_test, y_train, _ = split_dataset(X, y)
        X_test = X_test.copy()
        X_test["Glucose"] = 10000
        model = make_pipeline(LogisticRegression(max_iter=1000), True).fit(X_train, y_train)
        ix = FEATURES.index("Glucose")
        expected = mark_missing_zero(X_train)["Glucose"].median()
        self.assertAlmostEqual(model.named_steps["impute"].statistics_[ix], expected)
        _ = model.predict(X_test)
        self.assertAlmostEqual(model.named_steps["impute"].statistics_[ix], expected)

    def test_all_model_pipelines_fit_and_score(self):
        X, y = sample_data()
        for name, (model, _) in model_specs().items():
            with self.subTest(model=name):
                model.fit(X, y)
                predictions = model.predict(X)
                scores = decision_scores(model, X)
                self.assertEqual(len(predictions), len(X))
                self.assertTrue(set(predictions).issubset({0, 1}))
                self.assertTrue(np.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
