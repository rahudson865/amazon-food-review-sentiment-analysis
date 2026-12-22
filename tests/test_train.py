"""Unit tests for preprocessing and solver selection (unittest or pytest)."""

import unittest

import pandas as pd
from sklearn.pipeline import Pipeline

from train import build_models, normalize, prepare


class TrainingTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("Not<br> GOOD"), "not good")
        self.assertEqual(normalize(" Great &amp; tasty  "), "great & tasty")

    def test_duplicate(self):
        d = pd.DataFrame({"Text": ["Good", "good", "bad", "neutral"], "Score": [5, 4, 1, 3]})
        self.assertEqual(len(prepare(d)), 2)

    def test_conflicting_labels(self):
        d = pd.DataFrame({"Text": ["same", "same"], "Score": [1, 5]})
        self.assertTrue(prepare(d).empty)

    def test_binary_and_rating_labels(self):
        d = pd.DataFrame({"Text": ["terrible", "not bad", "neutral", "tasty", "excellent"],
                          "Score": [1, 2, 3, 4, 5]})
        self.assertEqual(set(prepare(d)["label"]), {0, 1})
        self.assertEqual(set(prepare(d, binary=False)["label"]), {1, 2, 3, 4, 5})
        self.assertEqual(len(prepare(d, binary=False)), 5)

    def test_rating_conflict_stricter_than_binary(self):
        d = pd.DataFrame({"Text": ["same", "same"], "Score": [4, 5]})
        self.assertEqual(len(prepare(d)), 1)
        self.assertTrue(prepare(d, binary=False).empty)

    def test_model_count_and_solver(self):
        binary = build_models("binary")
        ratings = build_models("ratings")
        self.assertEqual(len(binary), 6)
        self.assertEqual(len(ratings), 3)
        self.assertTrue(all(isinstance(model, Pipeline) for model in binary.values()))
        self.assertEqual(binary["balanced_logistic"].steps[-1][1].solver, "liblinear")
        self.assertEqual(ratings["balanced_logistic"].steps[-1][1].solver, "lbfgs")


if __name__ == "__main__":
    unittest.main()
