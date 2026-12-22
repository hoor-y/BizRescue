from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from predictor import (
    load_model,
    predict_companies,
    FEATURES
)


ROOT = Path(__file__).resolve().parents[1]


class BizRescueTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.model, cls.config = load_model()

        train = pd.read_csv(
            ROOT / "data" / "train.csv"
        )

        cls.sample = train[FEATURES].head(5).copy()


    def test_01_batch_prediction(self):

        results = predict_companies(
            self.sample,
            self.model,
            self.config
        )

        self.assertEqual(len(results), 5)

        self.assertTrue(
            results["Risk_Score"].between(0, 1).all()
        )


    def test_02_threshold_consistency(self):

        results = predict_companies(
            self.sample,
            self.model,
            self.config
        )

        expected = (
            results["Risk_Score"] >= 0.18
        ).astype(int)

        np.testing.assert_array_equal(
            results["Predicted_Class"],
            expected
        )


    def test_03_single_batch_consistency(self):

        batch = predict_companies(
            self.sample,
            self.model,
            self.config
        )

        for i in range(len(self.sample)):

            single = predict_companies(
                self.sample.iloc[[i]],
                self.model,
                self.config
            )

            self.assertAlmostEqual(
                single.iloc[0]["Risk_Score"],
                batch.iloc[i]["Risk_Score"],
                places=8
            )

            self.assertEqual(
                single.iloc[0]["Predicted_Class"],
                batch.iloc[i]["Predicted_Class"]
            )


    def test_04_feature_order(self):

        original = predict_companies(
            self.sample,
            self.model,
            self.config
        )

        reversed_columns = self.sample[
            FEATURES[::-1]
        ]

        reordered = predict_companies(
            reversed_columns,
            self.model,
            self.config
        )

        np.testing.assert_allclose(
            original["Risk_Score"],
            reordered["Risk_Score"]
        )


    def test_05_missing_column(self):

        invalid = self.sample.drop(
            columns=["Attr1"]
        )

        with self.assertRaises(ValueError):

            predict_companies(
                invalid,
                self.model,
                self.config
            )


    def test_06_unexpected_column(self):

        invalid = self.sample.copy()

        invalid["class"] = 0

        with self.assertRaises(ValueError):

            predict_companies(
                invalid,
                self.model,
                self.config
            )


    def test_07_invalid_numeric_input(self):

        invalid = self.sample.astype(object)

        invalid.iloc[0, 0] = "invalid"

        with self.assertRaises(ValueError):

            predict_companies(
                invalid,
                self.model,
                self.config
            )


    def test_08_infinite_value(self):

        invalid = self.sample.copy()

        invalid.iloc[0, 0] = np.inf

        with self.assertRaises(ValueError):

            predict_companies(
                invalid,
                self.model,
                self.config
            )


    def test_09_all_missing_values(self):

        invalid = pd.DataFrame(
            [[np.nan] * 64],
            columns=FEATURES
        )

        with self.assertRaises(ValueError):

            predict_companies(
                invalid,
                self.model,
                self.config
            )


    def test_10_partial_missing_values(self):

        sample = self.sample.copy()

        sample.iloc[0, 0] = np.nan

        results = predict_companies(
            sample,
            self.model,
            self.config
        )

        self.assertGreaterEqual(
            results.iloc[0]["Missing_Features"],
            1
        )


    def test_11_high_missingness_warning(self):

        sample = self.sample.copy()

        sample.iloc[0, :15] = np.nan

        results = predict_companies(
            sample,
            self.model,
            self.config
        )

        self.assertEqual(
            results.iloc[0]["Missingness_Warning"],
            "High missingness"
        )


    def test_12_final_test_reproducibility(self):

        test = pd.read_csv(
            ROOT / "data" / "test.csv"
        )

        saved = pd.read_csv(
            ROOT / "results" / "final_test"
            / "test_predictions.csv"
        )

        results = predict_companies(
            test[FEATURES],
            self.model,
            self.config
        )

        np.testing.assert_allclose(
            results["Risk_Score"],
            saved["Risk_Score"],
            rtol=1e-6,
            atol=1e-9
        )

        np.testing.assert_array_equal(
            results["Predicted_Class"],
            saved["Selected_Prediction"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)