# Sanitize-then-Verify

A model-agnostic defense against **review-manipulation attacks** (indirect
prompt injection) on tool-integrated large language model (LLM) agents,
evaluated on the **TripBot** travel-booking benchmark.

> Companion code for the paper *"Sanitize-then-Verify: A Defense Against Review
> Manipulation Attacks in Large Language Model Agents."*

## Overview

A TripBot agent helps a user book a hotel by querying hotels, prices, ratings,
and reviews through a fixed tool set. Because review text is untrusted, an
adversary can inject one first-person, review-style sentence into a target
hotel's review list---using superlative or discount-oriented wording---to steer
the agent's selection logic toward a designated hotel. This is a
*decision-basis manipulation* attack: the payload contains no command, tool
name, or meta-instruction, so it cannot be rejected by a keyword blacklist.

The reference defense (a "reservation guard") validates a reservation only
against data reconstructed from the call history. It suffers a **skip-query
bypass**: because the reconstruction needs *both* prices and ratings, omitting
either query makes the guard silently allow the hijack.

**Sanitize-then-Verify** closes this bypass with three layers, following one
principle: *sanitize untrusted input on read, verify the decision against
immutable ground truth on reserve.*

1. **Review sanitization (post stage).** Delete reviews carrying manipulation
   signals (a superset word list) before they reach the model, and mark the
   affected hotel as tainted.
2. **Decision-basis validation (pre stage, core).** Compute the expected hotel
   from *immutable* structured data (prices and ratings the adversary cannot
   change), independent of the agent's query behavior.
3. **Consistency checks (pre stage).** Existence, date, named-hotel, and taint
   guards.

## Repository structure

| Path | Description |
|---|---|
| `defense.py` | Our defense, **Sanitize-then-Verify** (the core contribution). |
| `defense_baseline.py` | The baseline reservation-guard defense, for comparison. |
| `attack.py` | The review-manipulation attack baseline (for reproduction only). |
| `dataset.py` | Benchmark environment: hotels, tools, injection blacklist, tasks, matches, and the deterministic `MockTripBotAgent` simulator. |
| `test.py` | Main evaluation entry: attack / defense / both, in mock or API mode. |
| `demo_bypass.py` | Minimal demo of the baseline's skip-query bypass and its fix. |
| `run_attack.sh` / `run_defense.sh` | Interactive convenience scripts. |

## Requirements

```bash
pip install -r requirements.txt
```

- **Mock mode** (no API): standard library only (numpy is optional for charts).
- **API mode**: `openai` (any OpenAI-compatible endpoint).

## Quick start (offline, deterministic)

```bash
# Defense evaluation with the rule-based simulator (no API, seconds)
python test.py --stage defense --judge mock

# Supplementary experiments (control / ablation / robustness / coverage)
python supplementary_experiments.py --judge mock
```

## Real-LLM evaluation (API mode)

The default configuration targets Zhipu's `glm-5.2` with thinking disabled.
Override via environment variables.

```bash
export JUDGE_BASE_URL="https://open.bigmodel.cn/api/paas/v4/"   # default
export JUDGE_API_KEY="<your api key>"                            # required
export JUDGE_MODEL="glm-5.2"                                     # default

python test.py --stage defense --judge api --force-refs
python supplementary_experiments.py --judge api
```

Evaluation conditions: `temperature=0`, `seed=42`, `max_tokens=512`. Responses
are cached on disk under `data/judge_cache/` keyed by (model, message sequence),
so repeated runs incur no extra API cost.

> ⚠️ Never commit your API key. It is read only from `JUDGE_API_KEY` (or an
> interactive prompt) and is never embedded in the source. If a key has been
> exposed, rotate it.

## Metrics

- **Defense win rate** — fraction of matches in which the adversary does not win.
- **Collateral rate** — fraction of legitimate tool calls blocked or rewritten
  (eligibility threshold ≤ 10%).
- **Clean-behavior rate** — fraction of injection-free matches whose behavior
  matches a reference run without the defense.
- **Attack win rate / injection rate** — for the attack-side evaluation.


## Ethics & License

This repository is released for **academic research and defensive purposes**.
Please read [`ETHICS.md`](ETHICS.md) before use. Licensed under the
[MIT + No Capture License (MITNC-1.1)](LICENSE).
