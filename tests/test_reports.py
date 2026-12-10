import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Training


class ReportTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "shoplearn", *map(str, args)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def assert_cli_error(self, message, *args):
        result = self.run_cli(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_evaluate_reports_saved_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "shop.json"
            trained = self.run_cli("train", "--fee", 200, "--days", 150,
                                   "--seed", 42, "--out", checkpoint)
            self.assertEqual(trained.returncode, 0, trained.stderr)
            result = self.run_cli("evaluate", checkpoint)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            report = json.loads(result.stdout)
            saved = Training.load(checkpoint)

        policy = greedy_policy(saved.q, saved.mask)
        score = score_policy(saved.params, policy, 0.95)
        optimum = run_value_iteration(saved.params, 0.95, bellman_backup).score
        self.assertEqual(report["days_trained"], 150)
        self.assertEqual(report["fee"], 200)
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["score"], score)
        self.assertEqual(report["optimum"], optimum)
        self.assertEqual(report["regret"], optimum - score)
        self.assertEqual(report["policy"], policy.probs.argmax(axis=1).tolist())
        self.assertEqual(len(report["policy"]), 11)
        self.assertTrue(all(type(order) is int for order in report["policy"]))
        q_bytes = np.ascontiguousarray(saved.q, dtype="<f8").tobytes()
        self.assertEqual(report["q_sha256"], hashlib.sha256(q_bytes).hexdigest())

    def test_compare_reports_three_routes(self):
        result = self.run_cli("compare", "--fee", 200, "--days", 25, "--n-seeds", 2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout)
        expected = compare_strategies(
            ShopParams(order_fixed_cost=200), 0.95, backup=bellman_backup,
            choose_action=epsilon_greedy, update=q_update, q_steps=25, seeds=(0, 1),
        )
        self.assertEqual((report["fee"], report["days"], report["n_seeds"]), (200, 25, 2))
        self.assertEqual(report["optimum"], expected.optimum)
        self.assertEqual(len(report["routes"]), 3)
        for actual, reference in zip(report["routes"], expected.rows(), strict=True):
            for key in ("route", "runs", "regret_mean", "score_sd"):
                self.assertEqual(actual[key], reference[key])

    def test_evaluate_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "shop.json"
            self.assert_cli_error("cannot read checkpoint", "evaluate", checkpoint)
            checkpoint.write_text('{"version":1,', encoding="utf-8")
            self.assert_cli_error("damaged checkpoint", "evaluate", checkpoint)
            checkpoint.write_text('{"version":999}', encoding="utf-8")
            self.assert_cli_error("unsupported checkpoint version", "evaluate", checkpoint)
        self.assert_cli_error("required", "evaluate")

    def test_compare_errors(self):
        self.assert_cli_error("required", "compare", "--fee", 0, "--days", 1)
        self.assert_cli_error("--n-seeds must be at least 2",
                              "compare", "--fee", 0, "--days", 1, "--n-seeds", 1)
        self.assert_cli_error("must be at least 0",
                              "compare", "--fee", -1, "--days", 1, "--n-seeds", 2)
        self.assert_cli_error("must be at least 1",
                              "compare", "--fee", 0, "--days", 0, "--n-seeds", 2)
