from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

from alpha_engine.alpha_embedding import AlphaEmbeddingEngine
from alpha_engine.data import download_market_data
from alpha_engine.evaluation import (
    build_brain_ready,
    build_research_pool,
    evaluate_population,
    print_candidate_debug,
    print_failure_summary,
    select_diverse_candidates,
)
from alpha_engine.genetic import GeneticEngine
from alpha_engine.llm_config import HYPOTHESIS_MIX_RATIO, RL_MODEL_NAME
from alpha_engine.llm_generator import OllamaAlphaGenerator
from alpha_engine.llm_hypothesis import LLMHypothesisGenerator
from alpha_engine.llm_reflector import LLMReflector
from alpha_engine.llm_scorer import LLMScorer
from alpha_engine.memory import AlphaMemory
from alpha_engine.meta_learning import MetaLearningEngine
from alpha_engine.ml_scoring import MLAlphaScorer
from alpha_engine.parser import AlphaParser
from alpha_engine.portfolio_engine import build_mega_alpha
from alpha_engine.regime_detection import current_market_regime
from alpha_engine.research_converter import ResearchIdeaConverter
from alpha_engine.rl_trainer import RLTrainer
from alpha_engine.storage import SQLiteResultStore
from alpha_engine.utils import AlphaCandidate, EngineConfig, setup_logging
from alpha_engine.wq_brain_submitter import RemoteSubmissionResult, WorldQuantBrainSubmitter


LOGGER = logging.getLogger(__name__)

# LLM-in-the-loop integration flags.
USE_LLM_REFLECTOR = True
USE_LLM_HYPOTHESIS = True
USE_LLM_SCORER = True
USE_RL_TRAINER = False


def build_config(args: argparse.Namespace) -> EngineConfig:
    tickers = tuple(ticker.strip().upper() for ticker in args.tickers.split(",") if ticker.strip())
    return EngineConfig(
        model=args.model,
        ollama_url=args.ollama_url,
        tickers=tickers,
        ticker_source=args.ticker_source,
        max_tickers=args.max_tickers,
        start=args.start,
        end=args.end,
        llm_seed_count=args.llm_seed_count,
        random_seed_count=args.random_seed_count,
        research_ideas=tuple(args.research_idea or []),
        research_ideas_file=args.research_ideas_file,
        portfolio_weighting=args.portfolio_weighting,
        population_size=args.population_size,
        generations=args.generations,
        storage_path=args.storage_path,
        csv_export_path=args.csv_export_path,
        checkpoint_path=args.checkpoint_path,
        random_state=args.random_state,
        correlation_threshold=args.correlation_threshold,
        hard_correlation_cap=args.hard_correlation_cap,
        evaluation_workers=args.evaluation_workers,
        max_submissions_per_run=args.max_submissions,
        brain_submit_enabled=args.brain_submit,
        brain_credentials_path=args.brain_credentials_path,
        audit_evaluation=args.audit_eval,
        debug_alpha_expression=args.debug_alpha,
        no_truncation=args.no_truncation,
        fresh_run=args.fresh_run,
        resume=args.resume,
        continuous=args.continuous,
        loop_sleep_seconds=args.loop_sleep_seconds,
        max_continuous_cycles=args.max_continuous_cycles,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alpha Intelligence System optimized for WorldQuant BRAIN")
    parser.add_argument("--model", default="phi", help="Ollama model name, e.g. phi or mistral")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--tickers", default=",".join(EngineConfig().tickers))
    parser.add_argument("--ticker-source", choices=("static", "sp500", "broad_us", "top3000_us"), default="static")
    parser.add_argument("--max-tickers", type=int, default=None)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--population-size", type=int, default=120)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--llm-seed-count", type=int, default=8)
    parser.add_argument("--random-seed-count", type=int, default=24)
    parser.add_argument("--research-idea", action="append", default=None)
    parser.add_argument("--research-ideas-file", default=None)
    parser.add_argument("--portfolio-weighting", choices=("equal", "regression"), default=EngineConfig().portfolio_weighting)
    parser.add_argument("--storage-path", default="artifacts/alpha_results.db")
    parser.add_argument("--csv-export-path", default="artifacts/alpha_results.csv")
    parser.add_argument("--checkpoint-path", default="artifacts/alpha_checkpoint.json")
    parser.add_argument("--random-state", type=int, default=7)
    parser.add_argument("--correlation-threshold", type=float, default=EngineConfig().correlation_threshold)
    parser.add_argument("--hard-correlation-cap", type=float, default=EngineConfig().hard_correlation_cap)
    parser.add_argument(
        "--evaluation-workers",
        type=int,
        default=EngineConfig().evaluation_workers,
        help="Process workers for alpha evaluation; 0 uses a conservative automatic setting.",
    )
    parser.add_argument(
        "--max-submissions",
        type=int,
        default=EngineConfig().max_submissions_per_run,
        help="Maximum number of strict brain-passing alphas to auto-promote into brain_results.json per run.",
    )
    parser.add_argument("--brain-submit", action="store_true", help="Submit strict passers to WorldQuant BRAIN using the WQ-Brain API flow.")
    parser.add_argument(
        "--brain-credentials-path",
        default=EngineConfig().brain_credentials_path,
        help="Path to a JSON file containing WorldQuant BRAIN credentials with email/password fields.",
    )
    parser.add_argument("--audit-eval", action="store_true")
    parser.add_argument("--debug-alpha", default=None)
    parser.add_argument("--no-truncation", action="store_true")
    parser.add_argument("--fresh-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continuous", action="store_true", help="Run the engine continuously generation after generation.")
    parser.add_argument(
        "--loop-sleep-seconds",
        type=int,
        default=EngineConfig().loop_sleep_seconds,
        help="Sleep interval between generations in continuous mode.",
    )
    parser.add_argument(
        "--max-continuous-cycles",
        type=int,
        default=None,
        help="Optional limit for continuous mode cycles; useful for testing.",
    )
    return parser.parse_args()


def _update_archive(archive: list[AlphaCandidate], candidates: list[AlphaCandidate], config: EngineConfig) -> list[AlphaCandidate]:
    combined = archive + candidates
    combined = [
        candidate
        for candidate in combined
        if candidate.metrics and candidate.metrics.is_valid and candidate.metrics.brain_passed
        and candidate.origin != "mega_alpha"
    ]
    combined.sort(key=lambda candidate: candidate.fitness, reverse=True)
    target_count = max(config.elite_count * 4, config.population_size // 4)
    return select_diverse_candidates(combined, target_count, config)


def _update_submission_pool(
    submission_pool: list[AlphaCandidate],
    candidates: list[AlphaCandidate],
    config: EngineConfig,
) -> list[AlphaCandidate]:
    merged: dict[str, AlphaCandidate] = {}
    for candidate in submission_pool + candidates:
        if candidate.metrics is None or not candidate.metrics.brain_passed:
            continue
        existing = merged.get(candidate.expression)
        if existing is None or candidate.metrics.brain_fitness > existing.metrics.brain_fitness:
            merged[candidate.expression] = candidate
    ordered = sorted(
        merged.values(),
        key=lambda candidate: candidate.metrics.brain_fitness if candidate.metrics is not None else float("-inf"),
        reverse=True,
    )
    target_count = max(config.top_k_print * 4, config.population_size // 4)
    return ordered[:target_count]


def _mix_population_with_hypotheses(
    base_population: list[AlphaCandidate],
    hypothesis_expressions: list[str],
    target_size: int,
    generation: int,
) -> list[AlphaCandidate]:
    if not hypothesis_expressions:
        return base_population[:target_size]

    hypothesis_target = max(1, int(round(target_size * HYPOTHESIS_MIX_RATIO)))
    mixed: list[AlphaCandidate] = []
    seen: set[str] = set()

    for expression in hypothesis_expressions:
        if len(mixed) >= hypothesis_target:
            break
        if expression in seen:
            continue
        seen.add(expression)
        mixed.append(AlphaCandidate(expression=expression, generation=generation, origin="llm_hypothesis"))

    for candidate in base_population:
        if len(mixed) >= target_size:
            break
        if candidate.expression in seen:
            continue
        seen.add(candidate.expression)
        mixed.append(candidate)

    if len(mixed) < target_size:
        for expression in hypothesis_expressions[hypothesis_target:]:
            if len(mixed) >= target_size:
                break
            if expression in seen:
                continue
            seen.add(expression)
            mixed.append(AlphaCandidate(expression=expression, generation=generation, origin="llm_hypothesis"))

    return mixed[:target_size]


def _prefilter_population_with_llms(
    population: list[AlphaCandidate],
    parser: AlphaParser,
    config: EngineConfig,
    ml_scorer: MLAlphaScorer | None,
    llm_scorer: LLMScorer | None,
) -> tuple[list[AlphaCandidate], dict[str, int]]:
    if not population:
        return [], {"input": 0, "ml_filtered": 0, "llm_filtered": 0, "retained": 0}

    ml_filtered = 0
    survivors: list[AlphaCandidate] = []
    survivor_scores: list[float | None] = []

    for candidate in population:
        prediction = None
        if ml_scorer is not None and ml_scorer.is_ready:
            try:
                parsed = parser.parse(candidate.expression)
                prediction = ml_scorer.predict(candidate.expression, parsed_expression=parsed)
            except Exception:
                prediction = None
            if prediction is not None and prediction < config.ml_score_threshold:
                ml_filtered += 1
                continue
        survivors.append(candidate)
        survivor_scores.append(prediction)

    if not survivors:
        return [], {
            "input": len(population),
            "ml_filtered": ml_filtered,
            "llm_filtered": 0,
            "retained": 0,
        }

    if llm_scorer is None:
        return survivors, {
            "input": len(population),
            "ml_filtered": ml_filtered,
            "llm_filtered": 0,
            "retained": len(survivors),
        }

    kept_expressions = set(llm_scorer.score_candidates([candidate.expression for candidate in survivors], survivor_scores))
    filtered = [candidate for candidate in survivors if candidate.expression in kept_expressions]
    llm_filtered = len(survivors) - len(filtered)
    return filtered, {
        "input": len(population),
        "ml_filtered": ml_filtered,
        "llm_filtered": llm_filtered,
        "retained": len(filtered),
    }


def _reflection_row(candidate: AlphaCandidate) -> dict[str, object] | None:
    metrics = candidate.metrics
    if metrics is None:
        return None
    return {
        "expression": candidate.expression,
        "sharpe": float(metrics.sharpe),
        "fitness": float(metrics.brain_fitness),
        "turnover": float(metrics.turnover),
        "fail_reason": metrics.brain_rejection_reason or metrics.rejection_reason,
        "correlation_flag": bool(metrics.max_correlation > 0.60 or metrics.correlation_penalty > 0.0),
    }


def _build_reflection_batches(
    evaluated: list[AlphaCandidate],
    research_pool: list[AlphaCandidate],
    brain_ready: list[AlphaCandidate],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    passed_source = brain_ready or research_pool
    failed_source = [
        candidate
        for candidate in evaluated
        if candidate.metrics is not None and not candidate.metrics.brain_passed
    ]
    passed_sorted = sorted(
        passed_source,
        key=lambda candidate: (
            candidate.metrics.brain_fitness if candidate.metrics is not None else float("-inf"),
            candidate.metrics.sharpe if candidate.metrics is not None else float("-inf"),
        ),
        reverse=True,
    )
    failed_sorted = sorted(
        failed_source,
        key=lambda candidate: (
            candidate.metrics.near_miss_score if candidate.metrics is not None else float("-inf"),
            candidate.metrics.test_sharpe if candidate.metrics is not None else float("-inf"),
        ),
        reverse=True,
    )

    passed_rows = [row for row in (_reflection_row(candidate) for candidate in passed_sorted[:5]) if row is not None]
    failed_rows = [row for row in (_reflection_row(candidate) for candidate in failed_sorted[:10]) if row is not None]
    return passed_rows, failed_rows


def _group_by_regime(candidates: list[AlphaCandidate]) -> dict[str, list[AlphaCandidate]]:
    grouped: dict[str, list[AlphaCandidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.metrics is None or not candidate.metrics.is_valid:
            continue
        grouped[candidate.metrics.best_regime].append(candidate)
    return {regime: members for regime, members in grouped.items() if members}


def _exploration_ratio(config: EngineConfig, generation: int) -> float:
    progress = generation / max(1, config.generations - 1)
    return float((config.exploration_start * (1.0 - progress)) + (config.exploitation_end * progress))


def _clamp_exploration(config: EngineConfig, value: float) -> float:
    lower = min(config.exploitation_end, config.exploration_start)
    upper = max(config.exploitation_end, config.exploration_start)
    return float(max(lower, min(upper, value)))


def _adaptive_exploration_ratio(
    current_ratio: float,
    research_count: int,
    brain_ready_count: int,
    best_near_miss: float,
    config: EngineConfig,
) -> float:
    target_research = max(10, int(config.population_size * config.survivor_fraction))
    ratio = current_ratio
    if brain_ready_count == 0:
        ratio += 0.08
    elif brain_ready_count >= 2:
        ratio -= 0.05

    if research_count < target_research:
        shortfall = (target_research - research_count) / max(1, target_research)
        ratio += 0.12 * shortfall
    elif research_count > int(target_research * 1.5):
        ratio -= 0.04

    if best_near_miss < 0.40:
        ratio += 0.05
    elif best_near_miss > 1.0:
        ratio -= 0.04

    return _clamp_exploration(config, ratio)


def _build_next_population(
    genetic_engine: GeneticEngine,
    parents: list[AlphaCandidate],
    generation: int,
    config: EngineConfig,
    meta_learning: MetaLearningEngine,
    memory: AlphaMemory,
    cluster_state,
    exploration_ratio: float,
    market_regime: str | None,
) -> list[AlphaCandidate]:
    if not parents:
        return genetic_engine.breed_next_generation(
            [],
            generation,
            target_size=config.population_size,
            meta_learning=meta_learning,
            memory=memory,
            cluster_state=cluster_state,
            exploration_ratio=exploration_ratio,
            regime_label=market_regime,
        )

    next_population: list[AlphaCandidate] = []
    seen: set[str] = set()
    grouped = _group_by_regime(parents)

    if grouped:
        regime_items = sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)
        remaining_slots = config.population_size
        for index, (regime_label, regime_parents) in enumerate(regime_items):
            if remaining_slots <= 0:
                break
            groups_left = len(regime_items) - index
            quota = max(1, remaining_slots // groups_left)
            bred = genetic_engine.breed_next_generation(
                regime_parents,
                generation,
                target_size=quota,
                meta_learning=meta_learning,
                memory=memory,
                cluster_state=cluster_state,
                exploration_ratio=exploration_ratio,
                regime_label=regime_label,
            )
            for candidate in bred:
                if candidate.expression not in seen and len(next_population) < config.population_size:
                    seen.add(candidate.expression)
                    next_population.append(candidate)
            remaining_slots = config.population_size - len(next_population)

    if len(next_population) < config.population_size:
        global_fill = genetic_engine.breed_next_generation(
            parents,
            generation,
            target_size=config.population_size - len(next_population),
            meta_learning=meta_learning,
            memory=memory,
            cluster_state=cluster_state,
            exploration_ratio=max(config.exploitation_end, exploration_ratio * 0.8),
            regime_label=market_regime,
        )
        for candidate in global_fill:
            if candidate.expression not in seen and len(next_population) < config.population_size:
                seen.add(candidate.expression)
                next_population.append(candidate)

    return next_population[: config.population_size]


def _save_checkpoint(
    generation: int,
    archive: list[AlphaCandidate],
    population: list[AlphaCandidate],
    config: EngineConfig,
    adaptive_exploration: float | None = None,
) -> None:
    checkpoint_path = Path(config.checkpoint_path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "next_generation": generation,
        "archive": [candidate.expression for candidate in archive],
        "population": [candidate.expression for candidate in population],
    }
    if adaptive_exploration is not None:
        payload["adaptive_exploration"] = float(adaptive_exploration)
    checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _clear_run_state(config: EngineConfig) -> None:
    for path in (
        Path(config.storage_path).resolve(),
        Path(config.csv_export_path).resolve(),
        Path(config.checkpoint_path).resolve(),
        config.best_alphas_path.resolve(),
        config.failed_patterns_path.resolve(),
        config.operator_scores_path.resolve(),
        config.correlation_stats_path.resolve(),
        config.brain_results_path.resolve(),
        (config.output_dir / "llm_reflections.jsonl").resolve(),
        (config.output_dir / "llm_hypotheses.jsonl").resolve(),
        (config.output_dir / "llm_scorer.jsonl").resolve(),
        (config.output_dir / "rl_training.jsonl").resolve(),
    ):
        try:
            if path.exists():
                path.unlink()
        except FileNotFoundError:
            continue


def _load_checkpoint(config: EngineConfig) -> dict | None:
    checkpoint_path = Path(config.checkpoint_path).resolve()
    if not checkpoint_path.exists():
        return None
    try:
        return json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        LOGGER.warning("Checkpoint at %s is invalid JSON and will be ignored.", checkpoint_path)
        return None


def _hydrate_candidates(expressions: list[str], generation: int, origin: str) -> list[AlphaCandidate]:
    seen: set[str] = set()
    hydrated: list[AlphaCandidate] = []
    for expression in expressions:
        if expression in seen:
            continue
        seen.add(expression)
        hydrated.append(AlphaCandidate(expression=expression, generation=generation, origin=origin))
    return hydrated


def _load_research_ideas(config: EngineConfig) -> list[str]:
    ideas = [idea.strip() for idea in config.research_ideas if idea.strip()]
    if not config.research_ideas_file:
        return ideas

    path = Path(config.research_ideas_file).resolve()
    if not path.exists():
        LOGGER.warning("Research ideas file not found: %s", path)
        return ideas

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ideas.append(stripped)
    return ideas


def _load_brain_results(config: EngineConfig) -> list[dict]:
    path = config.brain_results_path.resolve()
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        LOGGER.warning("brain_results.json at %s is invalid and will be reset on next write.", path)
        return []
    return payload if isinstance(payload, list) else []


def _brain_result_record(
    candidate: AlphaCandidate,
    generation: int,
    remote_result: RemoteSubmissionResult | None = None,
) -> dict[str, object]:
    metrics = candidate.metrics
    if metrics is None:
        raise ValueError("Cannot create a brain result record without metrics.")
    payload = {
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "generation": generation,
        "expression": candidate.expression,
        "brain_passed": True,
        "concept_tag": metrics.concept_tag,
        "sharpe": float(metrics.sharpe),
        "fitness": float(metrics.brain_fitness),
        "turnover": float(metrics.turnover),
        "test_sharpe": float(metrics.test_sharpe),
        "max_correlation": float(metrics.max_correlation),
        "best_regime": metrics.best_regime,
    }
    if remote_result is not None:
        payload["remote_status"] = remote_result.status
        payload["remote_submitted"] = bool(remote_result.submitted)
        payload["remote_rejection_reason"] = remote_result.primary_failure_reason()
        payload["remote_sharpe"] = remote_result.remote_sharpe
        payload["remote_fitness"] = remote_result.remote_fitness
        payload["remote_turnover"] = remote_result.remote_turnover
        payload["remote_sub_universe_sharpe"] = remote_result.remote_sub_universe_sharpe
        payload["remote_error"] = remote_result.error
        payload["worldquant_brain"] = remote_result.to_dict()
    return payload


def _persist_brain_results(results: list[dict], config: EngineConfig) -> None:
    path = config.brain_results_path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def _select_new_submissions(
    candidates: list[AlphaCandidate],
    config: EngineConfig,
    submitted_expressions: set[str],
    remaining_slots: int,
) -> list[AlphaCandidate]:
    if remaining_slots <= 0:
        return []
    eligible = [
        candidate
        for candidate in candidates
        if candidate.metrics is not None
        and candidate.metrics.brain_passed
        and candidate.expression not in submitted_expressions
    ]
    if not eligible:
        return []
    eligible.sort(
        key=lambda candidate: (
            candidate.metrics.brain_fitness,
            candidate.metrics.sharpe,
            candidate.metrics.novelty_score,
        ),
        reverse=True,
    )
    return eligible[:remaining_slots]


def _submit_to_worldquant_brain(
    submitter: WorldQuantBrainSubmitter | None,
    candidates: list[AlphaCandidate],
) -> dict[str, RemoteSubmissionResult]:
    if submitter is None or not candidates:
        return {}
    results: dict[str, RemoteSubmissionResult] = {}
    for candidate in candidates:
        results[candidate.expression] = submitter.submit_candidate(candidate)
    return results


def _apply_remote_feedback(
    records: list[dict],
    memory: AlphaMemory,
    meta_learning: MetaLearningEngine,
) -> int:
    if not records:
        return 0
    new_records = memory.ingest_remote_feedback(records)
    if not new_records:
        return 0
    meta_learning.update_remote_feedback(new_records)
    return len(new_records)


def print_top_candidates(candidates: list[AlphaCandidate], top_k: int) -> None:
    print("\n===== READY TO SUBMIT ALPHAS =====")
    if not candidates:
        print("No candidates passed the local BRAIN simulator.")
        return
    for candidate in candidates[:top_k]:
        metrics = candidate.metrics
        if metrics is None:
            continue
        print(candidate.expression)
        print(
            f"sharpe={metrics.sharpe:.3f} | fitness={metrics.brain_fitness:.3f} | turnover={metrics.turnover:.3f} | max_corr={metrics.max_correlation:.3f}"
        )


def _best_candidate_for_debug(candidates: list[AlphaCandidate]) -> AlphaCandidate | None:
    eligible = [candidate for candidate in candidates if candidate.metrics is not None]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda candidate: (
            candidate.metrics.brain_fitness,
            candidate.metrics.near_miss_score,
            candidate.metrics.sharpe,
        ),
    )


def _database_score(candidate: AlphaCandidate) -> tuple[float, float, float]:
    if candidate.metrics is None:
        return (float("-inf"), float("-inf"), float("-inf"))
    return (
        float(candidate.metrics.brain_fitness),
        float(candidate.metrics.sharpe),
        float(candidate.metrics.novelty_score),
    )


def _update_alpha_database(
    alpha_database: list[AlphaCandidate],
    candidates: list[AlphaCandidate],
    config: EngineConfig,
) -> list[AlphaCandidate]:
    merged: dict[str, AlphaCandidate] = {}
    for candidate in alpha_database + candidates:
        if candidate.metrics is None or not candidate.metrics.is_valid or candidate.daily_returns is None:
            continue
        existing = merged.get(candidate.expression)
        if existing is None or _database_score(candidate) > _database_score(existing):
            merged[candidate.expression] = candidate
    ordered = sorted(merged.values(), key=_database_score, reverse=True)
    return ordered[: config.guided_database_limit]


def _run_debug_alpha(
    expression: str,
    market_data,
    parser: AlphaParser,
    config: EngineConfig,
    memory: AlphaMemory,
    store: SQLiteResultStore,
    scorer: MLAlphaScorer | None,
) -> list[AlphaCandidate]:
    candidate = AlphaCandidate(expression=expression, origin="debug_alpha")
    evaluated = evaluate_population(
        candidates=[candidate],
        market_data=market_data,
        parser=parser,
        config=config,
        reference_candidates=[],
        memory=memory,
        scorer=scorer,
    )
    store.save_candidates(evaluated)
    print_failure_summary(evaluated)
    best = _best_candidate_for_debug(evaluated)
    if best is not None:
        print_candidate_debug(best, header="=== BEST ALPHA DEBUG ===")
    store.export_csv(config.csv_export_path)
    return evaluated


def run() -> list[AlphaCandidate]:
    setup_logging()
    args = parse_args()
    config = build_config(args)
    if config.fresh_run:
        _clear_run_state(config)

    parser = AlphaParser(config)
    llm_generator = OllamaAlphaGenerator(config, parser)
    genetic_engine = GeneticEngine(config, parser)
    research_converter = ResearchIdeaConverter(parser)
    ml_scorer = MLAlphaScorer(config, parser)
    store = SQLiteResultStore(config.storage_path)
    memory = AlphaMemory(config.storage_path, config)
    meta_learning = MetaLearningEngine(config.storage_path, config)
    cluster_engine = AlphaEmbeddingEngine(config)
    llm_reflector = LLMReflector(config.output_dir) if USE_LLM_REFLECTOR else None
    llm_hypothesis = LLMHypothesisGenerator(parser, config.output_dir) if USE_LLM_HYPOTHESIS else None
    llm_semantic_scorer = LLMScorer(config.output_dir) if USE_LLM_SCORER else None
    rl_trainer = RLTrainer(config.output_dir) if USE_RL_TRAINER else None
    brain_submitter = WorldQuantBrainSubmitter(config) if config.brain_submit_enabled else None

    try:
        memory.load_json_memory()
        meta_learning.load_json_scores()
        scorer_ready = ml_scorer.train()
        if scorer_ready:
            LOGGER.info(
                "ML alpha scorer trained on %s historical records with threshold %.3f",
                len(ml_scorer.training_records),
                config.ml_score_threshold,
            )
        else:
            LOGGER.info(
                "ML alpha scorer inactive; need at least %s historical records in %s and %s",
                config.ml_min_train_records,
                config.best_alphas_path.resolve(),
                config.failed_patterns_path.resolve(),
            )
        if rl_trainer is not None:
            rl_trainer.setup(RL_MODEL_NAME)
        market_data = download_market_data(config)
        market_regime, market_volatility, regime_threshold = current_market_regime(market_data, config.regime_lookback)
        LOGGER.info(
            "Detected market regime=%s | realized_vol=%.6f | threshold=%.6f",
            market_regime,
            market_volatility,
            regime_threshold,
        )

        if config.debug_alpha_expression:
            LOGGER.info("Running debug-alpha audit for expression: %s", config.debug_alpha_expression)
            return _run_debug_alpha(
                expression=config.debug_alpha_expression,
                market_data=market_data,
                parser=parser,
                config=config,
                memory=memory,
                store=store,
                scorer=ml_scorer,
            )

        archive: list[AlphaCandidate] = []
        submission_archive: list[AlphaCandidate] = []
        latest_research_pool: list[AlphaCandidate] = []
        latest_brain_ready: list[AlphaCandidate] = []
        alpha_database: list[AlphaCandidate] = []
        persisted_brain_results = _load_brain_results(config)
        historical_remote_feedback = _apply_remote_feedback(
            persisted_brain_results,
            memory=memory,
            meta_learning=meta_learning,
        )
        if historical_remote_feedback:
            LOGGER.info(
                "Loaded %s previously recorded WorldQuant BRAIN outcomes into memory and meta-learning.",
                historical_remote_feedback,
            )
        submitted_expressions = {
            str(item.get("expression", "")).strip()
            for item in persisted_brain_results
            if isinstance(item, dict) and str(item.get("expression", "")).strip()
        }
        run_submissions: list[AlphaCandidate] = []
        start_generation = 0
        completed_continuous_cycles = 0
        adaptive_exploration = _exploration_ratio(config, 0)

        checkpoint = _load_checkpoint(config) if (config.resume or config.continuous) and not config.fresh_run else None
        if checkpoint is not None:
            start_generation = int(checkpoint.get("next_generation", 0))
            adaptive_exploration = _clamp_exploration(
                config,
                float(checkpoint.get("adaptive_exploration", _exploration_ratio(config, start_generation))),
            )
            archive = _hydrate_candidates(checkpoint.get("archive", []), start_generation, "resume_archive")
            if archive:
                archive = [
                    candidate
                    for candidate in evaluate_population(
                        candidates=archive,
                        market_data=market_data,
                        parser=parser,
                        config=config,
                        reference_candidates=[],
                        memory=memory,
                        scorer=ml_scorer,
                    )
                    if candidate.metrics is not None and candidate.metrics.is_valid and candidate.metrics.brain_passed
                ]
                submission_archive = list(archive)
                alpha_database = _update_alpha_database(alpha_database, archive, config)
            population = _hydrate_candidates(checkpoint.get("population", []), start_generation, "resume_population")
            LOGGER.info("Resumed from checkpoint at generation %s with %s population members.", start_generation, len(population))
        else:
            llm_seeds = llm_generator.generate(config.llm_seed_count)
            research_ideas = _load_research_ideas(config)
            research_seeds = [alpha.expression for alpha in research_converter.convert_ideas(research_ideas)]
            if research_ideas:
                LOGGER.info(
                    "Loaded %s research ideas and converted %s into seed alphas.",
                    len(research_ideas),
                    len(research_seeds),
                )
            population = genetic_engine.initialize_population(
                llm_seeds,
                research_expressions=research_seeds,
                meta_learning=meta_learning,
                memory=memory,
                market_regime=market_regime,
            )
            if llm_hypothesis is not None:
                try:
                    population = _mix_population_with_hypotheses(
                        population,
                        llm_hypothesis.get_hypothesis_expressions(),
                        config.population_size,
                        generation=0,
                    )
                except Exception as exc:
                    LOGGER.warning("Failed to mix LLM hypotheses into initial population: %s", exc)
            adaptive_exploration = _clamp_exploration(config, _exploration_ratio(config, 0))

        LOGGER.info(
            "Starting engine with population=%s generations=%s tickers=%s continuous=%s remote_submit=%s",
            config.population_size,
            config.generations,
            len(market_data.tickers),
            config.continuous,
            bool(brain_submitter is not None),
        )

        generation = start_generation
        while config.continuous or generation < config.generations:
            generation_started = time.perf_counter()
            base_ratio = _exploration_ratio(config, generation % max(1, config.generations))
            exploration_ratio = _clamp_exploration(config, (0.70 * adaptive_exploration) + (0.30 * base_ratio))
            LOGGER.info("Evaluating generation %s with %s candidates", generation, len(population))
            prefilter_started = time.perf_counter()
            evaluation_population, filter_stats = _prefilter_population_with_llms(
                population=population,
                parser=parser,
                config=config,
                ml_scorer=ml_scorer,
                llm_scorer=llm_semantic_scorer,
            )
            prefilter_seconds = time.perf_counter() - prefilter_started
            if not evaluation_population:
                LOGGER.warning(
                    "LLM/ML pre-filter removed the full population; falling back to unfiltered candidates to avoid collapse."
                )
                evaluation_population = population
            if filter_stats["ml_filtered"] > 0 or filter_stats["llm_filtered"] > 0:
                LOGGER.info(
                    "Pre-filter retained %s/%s candidates | ml_filtered=%s | llm_filtered=%s",
                    len(evaluation_population),
                    filter_stats["input"],
                    filter_stats["ml_filtered"],
                    filter_stats["llm_filtered"],
                )
            evaluation_started = time.perf_counter()
            evaluated = evaluate_population(
                candidates=evaluation_population,
                market_data=market_data,
                parser=parser,
                config=config,
                reference_candidates=archive,
                memory=memory,
                scorer=None,
            )
            evaluation_seconds = time.perf_counter() - evaluation_started
            if config.audit_evaluation:
                print_failure_summary(evaluated)
                best_debug = _best_candidate_for_debug(evaluated)
                if best_debug is not None:
                    print_candidate_debug(best_debug)
            best_evaluated = _best_candidate_for_debug(evaluated)
            if best_evaluated is not None and best_evaluated.metrics is not None:
                LOGGER.info(
                    "Best alpha | sharpe=%.3f | fitness=%.3f | turnover=%.3f",
                    best_evaluated.metrics.sharpe,
                    best_evaluated.metrics.brain_fitness,
                    best_evaluated.metrics.turnover,
                )
            clustering_started = time.perf_counter()
            cluster_state = cluster_engine.annotate_candidates(evaluated, archive)
            clustering_seconds = time.perf_counter() - clustering_started
            store.save_candidates(evaluated)
            memory.ingest_candidates(evaluated)
            meta_learning.update_generation(evaluated)
            alpha_database = _update_alpha_database(alpha_database, evaluated, config)

            latest_research_pool = build_research_pool(evaluated, config)
            latest_brain_ready = build_brain_ready(evaluated, config)
            mega_started = time.perf_counter()
            mega_alpha = build_mega_alpha(
                latest_research_pool,
                market_data=market_data,
                parser=parser,
                config=config,
                comparison_pool=archive + latest_brain_ready,
            )
            mega_seconds = time.perf_counter() - mega_started
            if mega_alpha is not None:
                mega_alpha.generation = generation
                latest_brain_ready = build_brain_ready(latest_brain_ready + [mega_alpha], config)
                store.save_candidates([mega_alpha])
                LOGGER.info(
                    "Mega-alpha ready | sharpe=%.3f | fitness=%.3f | turnover=%.3f",
                    mega_alpha.metrics.sharpe if mega_alpha.metrics is not None else float("nan"),
                    mega_alpha.metrics.brain_fitness if mega_alpha.metrics is not None else float("nan"),
                    mega_alpha.metrics.turnover if mega_alpha.metrics is not None else float("nan"),
                )
            if llm_reflector is not None:
                try:
                    passed_rows, failed_rows = _build_reflection_batches(
                        evaluated=evaluated,
                        research_pool=latest_research_pool,
                        brain_ready=latest_brain_ready,
                    )
                    reflection = llm_reflector.reflect_on_batch(passed=passed_rows, failed=failed_rows)
                    llm_reflector.push_to_meta_learning(reflection, meta_learning)
                except Exception as exc:
                    LOGGER.warning("LLM reflection integration failed: %s", exc)
            archive = _update_archive(archive, latest_brain_ready, config)
            submission_archive = _update_submission_pool(submission_archive, latest_brain_ready, config)
            alpha_database = _update_alpha_database(alpha_database, archive + latest_brain_ready, config)

            remaining_submission_slots = max(0, config.max_submissions_per_run - len(run_submissions))
            new_submissions = _select_new_submissions(
                latest_brain_ready,
                config=config,
                submitted_expressions=submitted_expressions,
                remaining_slots=remaining_submission_slots,
            )
            if new_submissions:
                remote_submission_results = _submit_to_worldquant_brain(brain_submitter, new_submissions)
                run_submissions.extend(new_submissions)
                submitted_expressions.update(candidate.expression for candidate in new_submissions)
                persisted_brain_results.extend(
                    _brain_result_record(
                        candidate,
                        generation=generation,
                        remote_result=remote_submission_results.get(candidate.expression),
                    )
                    for candidate in new_submissions
                )
                remote_feedback_ingested = _apply_remote_feedback(
                    persisted_brain_results[-len(new_submissions) :],
                    memory=memory,
                    meta_learning=meta_learning,
                )
                _persist_brain_results(persisted_brain_results, config)
                meta_learning.update_submission_feedback(new_submissions)
                LOGGER.info(
                    "Auto-promoted %s submission-ready alphas this generation (run total=%s/%s).",
                    len(new_submissions),
                    len(run_submissions),
                    config.max_submissions_per_run,
                )
                if remote_submission_results:
                    remote_status_counts: dict[str, int] = defaultdict(int)
                    remote_reason_counts: dict[str, int] = defaultdict(int)
                    remote_errors: list[str] = []
                    for result in remote_submission_results.values():
                        remote_status_counts[result.status] += 1
                        reason = result.primary_failure_reason() or "remote_submitted"
                        remote_reason_counts[reason] += 1
                        if result.error:
                            remote_errors.append(result.error)
                    LOGGER.info("WorldQuant BRAIN remote submission statuses: %s", dict(remote_status_counts))
                    LOGGER.info("WorldQuant BRAIN remote outcome reasons: %s", dict(remote_reason_counts))
                    if remote_errors:
                        LOGGER.warning("WorldQuant BRAIN remote submission errors: %s", remote_errors[:3])
                if remote_feedback_ingested:
                    LOGGER.info(
                        "Ingested %s new remote BRAIN outcomes into the learning system with high weight.",
                        remote_feedback_ingested,
                    )

            memory.export_json_artifacts(archive[: max(config.top_k_print * 3, 10)])
            meta_learning.export_scores()
            ml_scorer.train()
            LOGGER.info(
                "research_valid=%s | brain_passed=%s | submitted=%s/%s | alpha_database=%s",
                len(latest_research_pool),
                len(latest_brain_ready),
                len(run_submissions),
                config.max_submissions_per_run,
                len(alpha_database),
            )
            if latest_brain_ready:
                leader = max(
                    latest_brain_ready,
                    key=lambda candidate: candidate.metrics.brain_fitness if candidate.metrics is not None else float("-inf"),
                )
                if leader.metrics is not None:
                    LOGGER.info(
                        "Best submit candidate | sharpe=%.3f | fitness=%.3f | turnover=%.3f | max_corr=%.3f",
                        leader.metrics.sharpe,
                        leader.metrics.brain_fitness,
                        leader.metrics.turnover,
                        leader.metrics.max_correlation,
                    )

            hard_valid_count = sum(
                1 for candidate in evaluated if candidate.metrics is not None and candidate.metrics.is_valid
            )
            best_research_score = max(
                (
                    candidate.metrics.near_miss_score
                    for candidate in latest_research_pool
                    if candidate.metrics is not None
                ),
                default=float("-inf"),
            )
            LOGGER.info(
                "Generation %s complete | hard_valid=%s | research_valid=%s | brain_passed=%s | archive=%s | best_near_miss=%.3f | exploration=%.2f",
                generation,
                hard_valid_count,
                len(latest_research_pool),
                len(latest_brain_ready),
                len(archive),
                best_research_score,
                exploration_ratio,
            )
            generation_seconds = time.perf_counter() - generation_started
            LOGGER.info(
                "Generation timing | gen=%s | total_s=%.3f | prefilter_s=%.3f | evaluate_s=%.3f | cluster_s=%.3f | mega_s=%.3f",
                generation,
                generation_seconds,
                prefilter_seconds,
                evaluation_seconds,
                clustering_seconds,
                mega_seconds,
            )
            adaptive_exploration = _adaptive_exploration_ratio(
                exploration_ratio,
                research_count=len(latest_research_pool),
                brain_ready_count=len(latest_brain_ready),
                best_near_miss=best_research_score if best_research_score != float("-inf") else -1.0,
                config=config,
            )

            if not config.continuous and generation == config.generations - 1:
                _save_checkpoint(
                    generation + 1,
                    archive,
                    latest_research_pool or archive,
                    config,
                    adaptive_exploration=adaptive_exploration,
                )
                break

            parents = genetic_engine.select_parents(
                alpha_database or latest_research_pool or evaluated,
                cluster_state=cluster_state,
                market_regime=market_regime,
            )
            population = _build_next_population(
                genetic_engine=genetic_engine,
                parents=parents,
                generation=generation + 1,
                config=config,
                meta_learning=meta_learning,
                memory=memory,
                cluster_state=cluster_state,
                exploration_ratio=exploration_ratio,
                market_regime=market_regime,
            )
            if llm_hypothesis is not None:
                try:
                    population = _mix_population_with_hypotheses(
                        population,
                        llm_hypothesis.get_hypothesis_expressions(),
                        config.population_size,
                        generation=generation + 1,
                    )
                except Exception as exc:
                    LOGGER.warning("Failed to mix LLM hypotheses into generation %s: %s", generation + 1, exc)
            _save_checkpoint(
                generation + 1,
                archive,
                population,
                config,
                adaptive_exploration=adaptive_exploration,
            )
            generation += 1

            if config.continuous:
                completed_continuous_cycles += 1
                if (
                    config.max_continuous_cycles is not None
                    and completed_continuous_cycles >= config.max_continuous_cycles
                ):
                    LOGGER.info(
                        "Continuous mode reached max cycle limit (%s); stopping cleanly.",
                        config.max_continuous_cycles,
                    )
                    break
                sleep_seconds = max(0, int(config.loop_sleep_seconds))
                LOGGER.info(
                    "Continuous mode sleeping for %s seconds before generation %s (adaptive exploration=%.2f).",
                    sleep_seconds,
                    generation,
                    adaptive_exploration,
                )
                time.sleep(sleep_seconds)

        final_pool = submission_archive or latest_brain_ready or archive
        final_pool = [
            candidate
            for candidate in sorted(
                final_pool,
                key=lambda candidate: candidate.metrics.brain_fitness if candidate.metrics is not None else float("-inf"),
                reverse=True,
            )
            if candidate.metrics is not None and candidate.metrics.brain_passed
        ]
        _persist_brain_results(persisted_brain_results, config)
        store.export_csv(config.csv_export_path)
        print_top_candidates(final_pool, config.top_k_print)
        LOGGER.info("Saved SQLite results to %s", Path(config.storage_path).resolve())
        LOGGER.info("Saved CSV export to %s", Path(config.csv_export_path).resolve())
        LOGGER.info("Saved checkpoint to %s", Path(config.checkpoint_path).resolve())
        LOGGER.info("Saved controlled submission results to %s", config.brain_results_path.resolve())
        return final_pool
    finally:
        meta_learning.close()
        memory.close()
        store.close()


if __name__ == "__main__":
    run()
