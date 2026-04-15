from __future__ import annotations

"""REINFORCE++ scaffold for future reward-based alpha language fine-tuning."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from alpha_engine.llm_config import RL_MODEL_NAME, RL_REWARD_WEIGHTS

LOGGER = logging.getLogger(__name__)

ENABLED = False


class RLTrainer:
    """Minimal PPO training scaffold around a small instruction-tuned model."""

    def __init__(self, artifact_dir: str | Path = ".") -> None:
        self.artifact_dir = Path(artifact_dir).resolve()
        self.checkpoint_dir = self.artifact_dir / "rl_checkpoints"
        self.log_path = self.artifact_dir / "rl_training.jsonl"
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.torch = None
        self._is_available = False

    def setup(self, model_name: str = RL_MODEL_NAME) -> bool:
        """Load model, tokenizer, and PPO trainer when dependencies are available."""

        if not ENABLED:
            LOGGER.info("RLTrainer is disabled by default; skipping setup.")
            return False

        try:
            import torch
            from transformers import AutoTokenizer
            from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            LOGGER.warning("RLTrainer dependencies unavailable: %s", exc)
            self._is_available = False
            return False

        try:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)
            config = PPOConfig(model_name=model_name, learning_rate=1e-5, batch_size=8, mini_batch_size=4)
            self.trainer = PPOTrainer(config=config, model=self.model, tokenizer=self.tokenizer)
            self._is_available = True
            LOGGER.info("RLTrainer initialized with model %s", model_name)
            return True
        except Exception as exc:  # pragma: no cover - optional dependency boundary
            LOGGER.warning("RLTrainer setup failed: %s", exc)
            self._is_available = False
            return False

    def generate_batch(self, n: int = 32) -> list[str]:
        """Generate candidate expressions from current model weights."""

        if not self._is_available or self.model is None or self.tokenizer is None:
            return []

        prompt = (
            "Generate one compact WorldQuant-style alpha expression using nested function calls only. "
            "Return only the expression."
        )
        expressions: list[str] = []
        try:
            inputs = self.tokenizer([prompt] * n, return_tensors="pt", padding=True, truncation=True)
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=48,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
            )
            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for text in decoded:
                candidate = text.splitlines()[-1].strip()
                if candidate:
                    expressions.append(candidate)
        except Exception as exc:  # pragma: no cover - optional dependency boundary
            LOGGER.warning("RLTrainer batch generation failed: %s", exc)
        return expressions[:n]

    def compute_rewards(self, expressions: list[str], simulator) -> list[float]:
        """Compute rewards using the simulator or simulator-like callable."""

        rewards: list[float] = []
        for expression in expressions:
            reward = 0.0
            try:
                metrics = self._evaluate_expression(expression, simulator)
                sharpe = float(getattr(metrics, "sharpe", 0.0))
                fitness = float(getattr(metrics, "fitness", getattr(metrics, "brain_fitness", 0.0)))
                turnover = float(getattr(metrics, "turnover", 1.0))
                turnover_penalty = max(0.0, (turnover - 0.7) / 0.3)
                reward = (
                    RL_REWARD_WEIGHTS["sharpe"] * sharpe
                    + RL_REWARD_WEIGHTS["fitness"] * fitness
                    + RL_REWARD_WEIGHTS["turnover"] * (1.0 - turnover_penalty)
                )
            except Exception as exc:  # pragma: no cover - defensive integration boundary
                LOGGER.warning("RLTrainer reward computation failed for expression %s: %s", expression, exc)
            rewards.append(float(reward))
        return rewards

    def train_step(self, expressions: list[str], rewards: list[float]) -> bool:
        """Run one PPO update step."""

        if not self._is_available or self.trainer is None or self.tokenizer is None or self.torch is None:
            return False
        if not expressions or not rewards or len(expressions) != len(rewards):
            return False

        try:
            prompt = "Improve this alpha idea:"
            queries = [prompt] * len(expressions)
            query_tensors = [
                self.tokenizer(query, return_tensors="pt", truncation=True)["input_ids"].squeeze(0)
                for query in queries
            ]
            response_tensors = [
                self.tokenizer(expression, return_tensors="pt", truncation=True)["input_ids"].squeeze(0)
                for expression in expressions
            ]
            reward_tensors = [self.torch.tensor(float(reward)) for reward in rewards]
            self.trainer.step(query_tensors, response_tensors, reward_tensors)
            return True
        except Exception as exc:  # pragma: no cover - optional dependency boundary
            LOGGER.warning("RLTrainer PPO step failed: %s", exc)
            return False

    def run_loop(self, simulator, n_steps: int = 1000) -> None:
        """Run the full PPO loop and checkpoint periodically."""

        if not self._is_available:
            LOGGER.info("RLTrainer loop skipped because setup is incomplete.")
            return

        for step in range(1, n_steps + 1):
            expressions = self.generate_batch()
            rewards = self.compute_rewards(expressions, simulator)
            self.train_step(expressions, rewards)
            diversity = len(set(expressions)) / max(1, len(expressions))
            self._append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "mean_reward": sum(rewards) / max(1, len(rewards)),
                    "max_reward": max(rewards) if rewards else 0.0,
                    "expression_diversity": diversity,
                }
            )
            if step % 100 == 0:
                self._save_checkpoint(step)

    def _evaluate_expression(self, expression: str, simulator) -> Any:
        if callable(simulator):
            return simulator(expression)
        if hasattr(simulator, "evaluate_expression"):
            return simulator.evaluate_expression(expression)
        raise TypeError("Simulator must be callable or expose evaluate_expression().")

    def _save_checkpoint(self, step: int) -> None:
        if self.model is None:
            return
        try:
            checkpoint_path = self.checkpoint_dir / f"step_{step}"
            self.model.save_pretrained(checkpoint_path)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(checkpoint_path)
        except Exception as exc:  # pragma: no cover - optional dependency boundary
            LOGGER.warning("RLTrainer checkpoint save failed: %s", exc)

    def _append_log(self, payload: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
