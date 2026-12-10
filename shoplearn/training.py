"""Run and persist the shop's Q-learning loop."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
VERSION = 1


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        if any(type(value) is not int or value < 0 for value in (self.fee, self.seed)):
            raise ValueError("fee and seed must be nonnegative integers")
        for name in ("alpha", "half_life", "epsilon"):
            if type(getattr(self, name)) not in (int, float):
                raise ValueError(f"{name} must be a number")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not self.half_life > 0:
            raise ValueError("half-life must be positive")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")


class Training:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.params = ShopParams(order_fixed_cost=settings.fee)
        self.env = InventoryEnv(self.params)
        self.mask = legal_mask(self.params)
        self.q = np.where(self.mask, 0.0, -np.inf)
        self.visits = np.zeros(self.mask.shape)
        self.days_trained = 0

    @classmethod
    def start(cls, settings: Settings):
        training = cls(settings)
        demand_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        training.env.reset(seed=demand_seed)
        training.agent_rng = np.random.default_rng(agent_seed)
        return training

    def advance(self, days: int):
        state = self.env.get_state()["stock"]
        settings = self.settings
        for _ in range(days):
            action = epsilon_greedy(self.q, state, settings.epsilon, self.mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step_size = settings.alpha / (1.0 + self.visits[state, action] / settings.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step_size, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()
        self.days_trained += days

    def save(self, path: Path):
        settings = asdict(self.settings)
        if settings["half_life"] == float("inf"):
            settings["half_life"] = "inf"
        payload = {
            "version": VERSION,
            "settings": settings,
            "days_trained": self.days_trained,
            "environment": self.env.get_state(),
            "agent_rng": self.agent_rng.bit_generator.state,
            "q": self.q[self.mask].tolist(),
            "visits": self.visits[self.mask].astype(int).tolist(),
        }
        temporary_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                    delete=False) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(payload, temporary, allow_nan=False)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"cannot read checkpoint {path}: {exc.strerror}") from exc
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"damaged checkpoint: {path}") from exc

        if not isinstance(payload, dict) or "version" not in payload:
            raise ValueError(f"damaged checkpoint: {path}")
        if type(payload["version"]) is not int or payload["version"] != VERSION:
            raise ValueError(f"unsupported checkpoint version: {path}")
        try:
            settings = payload["settings"]
            if settings["half_life"] == "inf":
                settings["half_life"] = float("inf")
            training = cls(Settings(**settings))
            days = payload["days_trained"]
            if type(days) is not int or days < 1:
                raise ValueError("invalid days trained")
            training.days_trained = days

            q = payload["q"]
            visits = payload["visits"]
            legal_count = int(training.mask.sum())
            if not isinstance(q, list) or len(q) != legal_count:
                raise ValueError("invalid Q-table size")
            if any(type(value) not in (int, float) for value in q) or not np.isfinite(
                np.asarray(q, dtype=float)
            ).all():
                raise ValueError("invalid Q-table entries")
            if not isinstance(visits, list) or len(visits) != legal_count:
                raise ValueError("invalid visit table size")
            if any(type(count) is not int or count < 0 for count in visits) or sum(visits) != days:
                raise ValueError("invalid visit counts")
            training.q[training.mask] = q
            training.visits[training.mask] = visits

            environment = payload["environment"]
            if (type(environment["day"]) is not int
                    or environment["day"] != days % training.params.horizon
                    or type(environment["stock"]) is not int
                    or environment["rng"] is None):
                raise ValueError("invalid shop state")
            training.env.set_state(environment)
            training.agent_rng = np.random.default_rng(0)
            training.agent_rng.bit_generator.state = payload["agent_rng"]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"damaged checkpoint: {path}") from exc
        return training
