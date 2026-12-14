#!/usr/bin/env python3
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

CLIENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT_DIR))

import validate_embedding_threading as validator


class ModelDirectoryTest(unittest.TestCase):
    def test_model_directories_follow_canonical_naming(self):
        for key, config in validator.MODELS.items():
            with self.subTest(model=key):
                expected = f"{config['name']}_{config['dtype']}"
                self.assertEqual(config["directory"], expected)


class ValidateVectorTest(unittest.TestCase):
    def test_valid_vector(self):
        vector = validator.validate_vector([1.0, 0.0], 2, "test")
        np.testing.assert_array_equal(vector, [1.0, 0.0])

    def test_invalid_vectors(self):
        cases = {
            "wrong_dimension": [1.0],
            "wrong_shape": [[1.0, 0.0]],
            "nan": [float("nan"), 1.0],
            "infinity": [float("inf"), 1.0],
            "zero_norm": [0.0, 0.0],
        }

        for name, vector in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    validator.validate_vector(vector, 2, name)


class CompareTest(unittest.TestCase):
    def test_identical_vectors(self):
        vector = np.array([1.0, 0.0])
        cosine, difference = validator.compare(vector, vector)

        self.assertAlmostEqual(cosine, 1.0)
        self.assertEqual(difference, 0.0)

    def test_orthogonal_vectors(self):
        cosine, difference = validator.compare(
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        )

        self.assertAlmostEqual(cosine, 0.0)
        self.assertAlmostEqual(difference, 1.0)

    def test_opposite_vectors(self):
        cosine, difference = validator.compare(
            np.array([1.0, 0.0]),
            np.array([-1.0, 0.0]),
        )

        self.assertAlmostEqual(cosine, -1.0)
        self.assertAlmostEqual(difference, 2.0)

    def test_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            validator.compare(
                np.array([1.0, 0.0]),
                np.array([1.0]),
            )


class RepeatabilityTest(unittest.TestCase):
    def test_identical_vectors_across_two_and_three_runs(self):
        for count in (6, 9):
            with self.subTest(count=count):
                vectors = [
                    np.array([1.0, 0.0]) for _ in range(count)
                ]

                with redirect_stdout(io.StringIO()):
                    result = validator.report_repeatability(
                        vectors, "single", expected_count=count
                    )

                self.assertTrue(result)

    def test_different_vectors_detected(self):
        vectors = [np.array([1.0, 0.0]) for _ in range(6)]
        vectors[-1] = np.array([0.0, 1.0])

        output = io.StringIO()

        with redirect_stdout(output):
            result = validator.report_repeatability(
                vectors, "default"
            )

        self.assertFalse(result)
        self.assertIn("exact_match=False", output.getvalue())
        self.assertIn("min_cosine=0.000000000000", output.getvalue())
        self.assertIn("max_abs_diff=1", output.getvalue())

    def test_incorrect_sample_count_rejected(self):
        vectors = [np.array([1.0, 0.0]) for _ in range(5)]

        with self.assertRaises(ValueError):
            validator.report_repeatability(vectors, "default")

    def test_insufficient_expected_count_rejected(self):
        with self.assertRaises(ValueError):
            validator.report_repeatability(
                [np.array([1.0, 0.0])],
                "default",
                expected_count=1,
            )


class BaselineComparisonTest(unittest.TestCase):
    def test_exact_match_counts(self):
        baseline = np.array([1.0, 0.0])
        different = np.array([0.0, 1.0])

        vectors = {
            "default": [baseline, different, baseline],
            "single": [baseline, baseline, baseline],
        }

        output = io.StringIO()

        with redirect_stdout(output):
            validator.report_baseline_comparison(vectors)

        self.assertIn(
            "Android baseline (default): exact_matches=2/3",
            output.getvalue(),
        )
        self.assertIn(
            "Android baseline (single): exact_matches=3/3",
            output.getvalue(),
        )


class RunDirectoryValidationTest(unittest.TestCase):
    def run_validator(self, *directories):
        return subprocess.run(
            [
                sys.executable,
                str(CLIENT_DIR / "validate_embedding_threading.py"),
                "--run-dirs",
                *directories,
            ],
            capture_output=True,
            text=True,
        )

    def test_duplicate_run_directories_rejected(self):
        result = self.run_validator("run_1", "run_1")

        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "Result directories must be distinct experimental runs",
            result.stderr,
        )

    def test_single_run_directory_rejected(self):
        result = self.run_validator("run_1")

        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
