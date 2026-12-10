import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Training


class TrainTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_train(self, days, output, *options, fee=200):
        return subprocess.run(
            [sys.executable, "-m", "shoplearn", "train",
             "--fee", str(fee), "--seed", "42", "--days", str(days),
             "--out", str(output), *map(str, options)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def train_ok(self, *args, **kwargs):
        result = self.run_train(*args, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_resume_matches_continuous_and_reference(self):
        continuous = self.directory / "continuous.json"
        settings = ("--alpha", "0.7", "--half-life", "13.5", "--epsilon", "0.35")
        self.train_ok(237, continuous, *settings)
        expected = Training.load(continuous)

        for split in (1, 99, 100, 101, 200):
            with self.subTest(split=split):
                checkpoint = self.directory / "resume.json"
                self.train_ok(split, checkpoint, *settings)
                self.train_ok(237 - split, checkpoint, "--resume", checkpoint)
                resumed = Training.load(checkpoint)
                self.assertEqual(resumed.days_trained, 237)
                self.assertEqual(resumed.q.tobytes(), expected.q.tobytes())
                self.assertEqual(checkpoint.read_bytes(), continuous.read_bytes())

        reference_tables = []

        def record_update(q, *args):
            q_update(q, *args)
            if not reference_tables:
                reference_tables.append(q)

        run_q_learning(ShopParams(order_fixed_cost=200), GAMMA, 237, 42,
                       epsilon_greedy, record_update, 0.7, 13.5, 0.35)
        self.assertEqual(reference_tables[0].tobytes(), expected.q.tobytes())

    def test_invalid_resume_preserves_existing_output(self):
        output = self.directory / "output.json"
        self.train_ok(100, output, "--half-life", "inf")
        self.train_ok(1, output, "--resume", output, "--half-life", "inf")
        original = output.read_bytes()
        damaged = self.directory / "damaged.json"
        damaged.write_bytes(original[:50])
        unsupported = self.directory / "unsupported.json"
        payload = json.loads(original)
        payload["version"] += 1
        unsupported.write_text(json.dumps(payload), encoding="utf-8")

        for source, options, message in (
            (self.directory / "missing.json", (), "cannot read checkpoint"),
            (damaged, (), "damaged checkpoint"),
            (unsupported, (), "unsupported checkpoint version"),
            (output, ("--epsilon", "0"), "--epsilon does not match"),
        ):
            with self.subTest(message=message):
                result = self.run_train(1, output, "--resume", source, *options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(output.read_bytes(), original)
