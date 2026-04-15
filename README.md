# Alpha Engine

A production-style quantitative alpha research system that generates, mutates, scores, and manages WorldQuant-style formula expressions end to end.

The project combines symbolic search, local/remote LLM guidance, robust evaluation, and optional WorldQuant BRAIN submission in a single pipeline.

## What This Engine Does

- Generates candidate alphas from multiple sources:
	- Ollama local model seeds (for example, `phi` or `mistral`)
	- deterministic/random template generation
	- research-idea conversion (natural language idea -> formula)
	- memory-informed and meta-learning-informed mutations
- Validates formulas with a parser/AST layer before expensive evaluation.
- Backtests and scores candidates with multi-objective fitness.
- Applies local BRAIN-like constraints (Sharpe, turnover, sub-universe, correlation caps).
- Builds portfolio-level mega alpha combinations from top candidates.
- Stores full run history to SQLite/CSV plus JSON artifacts for learning.
- Optionally performs real WorldQuant BRAIN submission via API.
- Supports continuous self-improving loops with checkpointing/resume.

## Core Features (Explained)

### 1. Multi-source Alpha Generation

- `alpha_engine/llm_generator.py`
	- Calls Ollama and requests syntactically constrained alpha expressions.
	- If Ollama is unavailable or low quality, falls back to curated formulaic seeds.
- `alpha_engine/genetic.py`
	- Initializes population from LLM, research, and memory seeds.
	- Uses mutation/crossover with regime-aware and diversity-aware parent selection.

### 2. Safe Expression Parsing + Structural Constraints

- `alpha_engine/parser.py`
	- Parses expression grammar into AST nodes.
	- Validates allowed operators/variables and structure constraints.
	- Normalizes expressions into engine-compatible form.

### 3. Market Data + Universe Building

- `alpha_engine/data.py`
	- Downloads OHLCV with `yfinance`.
	- Supports ticker source modes: `static`, `sp500`, `broad_us`, `top3000_us`.
	- Filters broad universes toward common equities and ranks liquidity for `top3000_us`.
	- Caches resolved universes to reduce repeated build time.

### 4. Evaluation + BRAIN-style Simulation

- `alpha_engine/evaluation.py`
	- Computes candidate metrics such as Sharpe, stability, novelty, regime behavior, overfit penalties, correlation penalties, and rejection reasons.
	- Supports process pool evaluation workers for faster runs.
- `alpha_engine/brain_simulator.py`
	- Applies cross-sectional ranking, group neutralization, normalization, truncation, and turnover logic.
	- Computes sub-universe performance and pass/fail against local BRAIN gates.

### 5. Portfolio Construction

- `alpha_engine/portfolio_engine.py`
	- Combines top candidates into mega-alpha payloads.
	- Supports `equal` and `regression` weighting.

### 6. Learning Loops (Memory + Meta + ML + LLM)

- `alpha_engine/memory.py`
	- Keeps success/failure records, signatures, and operator/structure concept counters.
- `alpha_engine/meta_learning.py`
	- Updates operator/feature/structure/concept scores from generation outcomes and remote feedback.
- `alpha_engine/ml_scoring.py`
	- Trains an MLP regressor on historical best/failed artifacts to prefilter low-probability candidates.
- `alpha_engine/llm_hypothesis.py`
	- Uses Groq/OpenAI-compatible chat completion to propose grounded hypothesis candidates from local memory context.
- `alpha_engine/llm_scorer.py`
	- Uses semantic LLM scoring for uncertain candidates between ML thresholds.
- `alpha_engine/llm_reflector.py`
	- Performs post-batch reflection and injects suggestions back into meta-learning.

### 7. Storage + Artifacts + Reproducibility

- `alpha_engine/storage.py`
	- Writes full candidate metrics to SQLite and exports CSV.
- `artifacts/`
	- Contains checkpoints, best/failed alpha memory files, debug/eval CSVs, LLM logs, and verification outputs.

### 8. Optional Real WorldQuant BRAIN Submission

- `alpha_engine/wq_brain_submitter.py`
	- Authenticates with WorldQuant BRAIN credentials.
	- Starts simulations, polls status, reads checks, attempts submit, and records remote metrics/feedback.
	- Handles biometric-required scenarios cleanly.

### 9. Continuous Autonomous Mode

- `alpha_engine/main.py`
	- Supports long-running cycle mode (`--continuous`).
	- Sleeps between cycles, checkpoints progress, and resumes from checkpoints.

## Project Layout

```text
alpha_engine/
	main.py                   # CLI entrypoint and orchestration
	parser.py                 # Formula parser/validator
	genetic.py                # Evolution engine
	evaluation.py             # Candidate evaluation + gating
	brain_simulator.py        # BRAIN-style local simulation
	data.py                   # Data download + universe resolution
	memory.py                 # Historical memory and signatures
	meta_learning.py          # Operator/structure/feature/concept scoring updates
	ml_scoring.py             # ML prefiltering model
	llm_generator.py          # Ollama seed generation
	llm_hypothesis.py         # Groq-driven hypothesis generation
	llm_scorer.py             # Semantic uncertain-candidate filtering
	llm_reflector.py          # LLM reflection for search-direction updates
	portfolio_engine.py       # Mega-alpha weighting and construction
	wq_brain_submitter.py     # Optional remote submission workflow

artifacts/                  # Run outputs, checkpoints, debug logs, memory JSONs
```

## Installation

### 1. Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## Quick Start

```powershell
python -m alpha_engine.main --model phi --population-size 120 --generations 12
```

## Main CLI Options

### Universe and Data

- Static ticker list:

```powershell
python -m alpha_engine.main --tickers AAPL,MSFT,NVDA
```

- Broad US source:

```powershell
python -m alpha_engine.main --ticker-source broad_us --max-tickers 1000
```

- Liquidity-ranked top universe:

```powershell
python -m alpha_engine.main --ticker-source top3000_us --max-tickers 3000
```

First `top3000_us` build is slower because it ranks broad US symbols by dollar volume and caches to `artifacts/universe_cache.json`.

### Research Idea Seeding

```powershell
python -m alpha_engine.main --research-idea "volume spike leads to reversal"
python -m alpha_engine.main --research-ideas-file artifacts/research_ideas.txt
```

### Evaluation and Debug

```powershell
python -m alpha_engine.main --audit-eval --population-size 8 --generations 1
python -m alpha_engine.main --debug-alpha "rank(ts_rank(close, 10))"
python -m alpha_engine.main --evaluation-workers 2
python -m alpha_engine.main --no-truncation
```

### Portfolio Weighting

```powershell
python -m alpha_engine.main --portfolio-weighting regression
```

### Continuous Mode

```powershell
python -m alpha_engine.main --continuous --loop-sleep-seconds 300 --resume
python -m alpha_engine.main --continuous --loop-sleep-seconds 1 --max-continuous-cycles 2 --resume
```

### LLM-in-the-loop (Groq)

Set a Groq key before running to activate hypothesis/scorer/reflection layers.

```powershell
$env:GROQ_API_KEY="your_key_here"
python -m alpha_engine.main --population-size 120 --generations 12
```

### Local BRAIN Gate + Submission Controls

```powershell
python -m alpha_engine.main --max-submissions 3
python -m alpha_engine.main --brain-submit --brain-credentials-path credentials.worldquant.json
```

Use `credentials.worldquant.example.json` as the template. You can also set environment variables `WQ_BRAIN_EMAIL` and `WQ_BRAIN_PASSWORD`.

## Output Files

Common generated files in `artifacts/` include:

- `alpha_results.db` and `alpha_results.csv`: complete candidate history
- `best_alphas.json`: top local winners
- `failed_patterns.json`: rejected pattern memory
- `operator_scores.json`: meta-learning score snapshots
- `brain_results.json`: strict passers (plus optional remote payload)
- `alpha_checkpoint.json`: checkpoint for resume/continuous mode
- `llm_hypotheses.jsonl`, `llm_scorer.jsonl`, `llm_reflections.jsonl`: LLM traces

## Validation Rules and Guardrails

- Expression parser checks allowed operators/variables and malformed syntax.
- Local BRAIN pass gate uses:
	- minimum Sharpe
	- turnover bounds
	- sub-universe Sharpe floor
	- hard correlation cap
- Overfit penalties account for train/test Sharpe divergence.
- Novelty/diversity penalties reduce crowding and repeated failure structures.

## Dependencies

Major libraries used:

- `numpy`, `pandas`
- `yfinance`, `requests`, `beautifulsoup4`
- `scikit-learn`
- `openai`
- `torch`, `transformers`, `trl`

## Notes

- If Ollama is unavailable, the engine falls back to curated deterministic seeds.
- If Groq key is not present, Groq-dependent layers are skipped and the core engine still runs.
- The repository currently includes many artifact files from prior runs; that is normal for this research workflow.
