# Generate Then Judge for Text-to-SQL with a Small Language Model

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Benchmark: BIRD](https://img.shields.io/badge/benchmark-BIRD-6f42c1)](https://bird-bench.github.io/)
[![Base model: Qwen2.5-Coder-7B](https://img.shields.io/badge/base-Qwen2.5--Coder--7B-7c3aed)](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
[![Open demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/selimsidan/generate-then-judge-sql/blob/main/notebooks/90_demo.ipynb)

A generate-then-judge text-to-SQL system built from one frozen 7B open model and two small LoRA adapters. A generator
trained with supervised fine-tuning and reinforcement learning proposes multiple SQL queries. Each distinct query is
executed, and a learned judge reads both the query and its result before a judge-weighted vote selects the answer.

On [BIRD](https://bird-bench.github.io/) dev, the complete system raises execution accuracy from **53.9%** for
Qwen2.5-Coder-7B-Instruct zero-shot to **65.9%**. It uses only BIRD's training questions, a single frozen base model,
and two lightweight adapters.

> **Project status:** the core system, evaluation harness, SFT, DPO, RL, judge, answer-time selection, ablation code,
> and demo are implemented, the final ablation run (notebooks `87`, `88`) is complete, and the two adapters are public
> on [Hugging Face](https://huggingface.co/selimsidan/generate-then-judge-sql). The remaining work is a public demo
> trial and the final report.

## Contents

- [Why generate, then judge?](#why-generate-then-judge)
- [System](#system)
- [Results](#results)
- [What the judge learns](#what-the-judge-learns)
- [The efficiency study](#the-efficiency-study)
- [Experimental protocol](#experimental-protocol)
- [Reproducing the project](#reproducing-the-project)
- [Demo](#demo)
- [Repository map](#repository-map)
- [Limitations](#limitations)

## Why generate, then judge?

Text-to-SQL maps a natural-language question and a database schema to an executable SQL query. Strong systems often
combine several calls to very large proprietary models. This project asks how far a small, locally deployable open
model can be pushed with modest new data, few trainable parameters, and modest compute.

The key observation is that the model's samples often contain a correct query even when its single greedy answer is
wrong. On BIRD dev, the generator alone reaches **60.3%** execution accuracy, while at least one of its 17 candidates
is correct for **75.6%** of questions. The project therefore separates proposing answers from choosing among them.

The current research questions are:

1. How far can a 7B open model be improved without large synthetic corpora or full-model training?
2. How much of the gap between one answer and the best of the model's own samples can a judge close?
3. How much comes from training the generator with SFT and RL, and how much comes from answer-time selection?
4. How does accuracy scale with the number of sampled queries?

## System

```mermaid
flowchart LR
    B["Frozen Qwen2.5-Coder-7B"]
    B -->|"generator LoRA"| G["1 greedy + 16 sampled SQL queries"]
    G --> X["Execute each distinct query with a 1 s cap"]
    X --> J["Judge LoRA reads SQL + execution result"]
    J --> V["Judge-weighted vote over result groups"]
    V --> A["Selected SQL and result"]
    B -->|"judge LoRA"| J
```

The base model is loaded once with both adapters.

### 1. Executed training data

BIRD supplies one reference query per training question. The project expands this supervision by sampling from the
base model, rewriting reference queries, and running a three-round cost-guided search. Every generated query is
executed and stored with its correctness and query cost. A quality filter removes coincidental matches such as an
unordered first-row query that happens to return the reference answer.

This executed candidate pool supports the SFT targets, DPO pairs, RL rewards, judge training examples, and the
secondary efficiency study.

### 2. Generator

The generator is a rank-16 LoRA adapter on Qwen2.5-Coder-7B-Instruct. Four controlled SFT variants were compared:
reference-query targets, cheapest-correct targets, cost-weighted correct targets, and efficiency-tagged targets. The
selected SFT model was then trained further with GRPO-style reinforcement learning using execution feedback. A wrong
query receives zero reward; a correct query receives a reward around one, adjusted slightly by cost.

At answer time the generator writes up to 17 queries: one greedy answer, eight samples from its standard prompt, and
eight from an efficiency-oriented prompt. Equivalent SQL strings are deduplicated before execution.

### 3. Judge

The judge is a second LoRA adapter on the same frozen model, initialized from the generator adapter. It was trained on
55,904 executed candidates from 8,141 training questions. For each candidate it reads:

- the question, evidence, and database schema;
- the candidate SQL; and
- what the query returned: its row count and first five rows, an error, or a timeout.

The judge's score is the probability of `yes` rather than `no` when asked whether the candidate answers the question.
On held-out validation databases, the score separates correct from incorrect candidates with an AUC of **0.90**.

### 4. Answer-time selection

Every distinct candidate is compiled and executed in parallel with a one-second cap. Candidates with the same result
form a vote group. The final method, selected on validation, weights each group's votes by the judge's confidence and
returns the SQL from the winning group that the judge scores highest.

## Results

### Component ladder

Execution accuracy (EX, %) after each completed stage:

| System | Validation | Dev | Mini-dev |
|---|---:|---:|---:|
| Base model, zero-shot | 64.4 | 53.9 | 47.8 |
| + supervised fine-tuning | 70.1 | 58.3 | 52.0 |
| + reinforcement learning, generator alone | 73.4 | 60.3 | 55.4 |
| + 17 candidates, SQL-only judge | 73.7 | 62.7 | 56.4 |
| Judge reads SQL and execution result | 76.7 | 66.2 | 60.8 |
| **+ judge-weighted result vote, final system** | **76.9** | **65.9** | **60.2** |
| Oracle over the same 17 candidates | 82.4 | 75.6 | 73.0 |

All choices were made on the four held-out training databases. Dev and mini-dev were not used to choose the system.
The weighted vote is the final method because it had the highest validation EX, even though the judge alone is
slightly higher on the two test splits.

The complete system gains **12.0 points** over the base model on dev. The generator's oracle gap is 15.3 points, and
the final system recovers 5.6 of them, or 37%. Its dev EX has a 95% bootstrap interval of **[63.6, 68.4]**.

### Published-model comparison

Each model was run in the same evaluation harness with its own published prompt.

| Model | Parameters | BIRD dev EX |
|---|---:|---:|
| Qwen2.5-Coder-Instruct, zero-shot | 32B | 61.4 |
| OmniSQL | 7B | 62.6 |
| **This project** | **7B + two LoRA adapters** | **65.9** |
| Arctic-Text2SQL-R1 | 7B | 67.3 |

Unlike OmniSQL and Arctic-Text2SQL-R1, which were trained on large synthetic corpora, this system uses BIRD's training
questions and the new executed queries derived from them.

## What the judge learns

Reading execution results is the largest answer-selection gain. The result-aware judge learns to reject candidates
that do not compile or return no rows. For example, it can distinguish a plausible filter that returns nothing from
another capitalization of the same value that returns the expected rows, even when the SQL alone looks reasonable.

The remaining errors are harder: a wrong join or missing filter can still return plausible rows. Among candidates
that return rows, the judge separates correct from incorrect answers much less strongly. This is the largest part of
the remaining gap to the candidate oracle.

## The efficiency study

The project began as **Correct Is Not Enough**, a study of efficiency-aware text-to-SQL. The measurements changed its
direction.

After extensive sampling, rewriting, and cost-guided search, a correct query at least twice as cheap as the reference
exists for only **8.4%** of training questions and **4.3%** of validation questions. Among the generator's correct
samples for a dev question, the costliest query has a median cost equal to the cheapest. In other words, BIRD offers
little efficiency variation for the model to learn from.

Cheapest-target SFT produced a small cost reduction without a significant accuracy loss. Stronger DPO reduced cost
more, but lost 3.3 EX points and often learned fragile shortcuts; a DPO continuation from the RL generator collapsed
on validation. The efficiency question therefore remains as a completed negative and secondary study, while the main
project focuses on correctness through generation, execution, and learned selection.

## Experimental protocol

| Split | Questions | Databases | Use |
|---|---:|---:|---|
| BIRD train | 9,428 | 69 | Training-data source |
| Held-out train databases | 579 | 4 | Validation and all model selection |
| BIRD dev | 1,534 | 11 | Test |
| BIRD mini-dev | 500 | 11 | Re-annotated test subset |

- Whole databases, rather than random questions, are held out for validation.
- Dev and mini-dev are evaluated only for completed systems and never drive a design choice.
- Execution accuracy compares the predicted and reference result sets using the BIRD evaluation protocol.
- Query cost is measured with deterministic SQLite virtual-machine steps and checked against wall-clock ordering.
- Runs record the Git commit, model revision, configuration, machine information, and package versions.
- Training and large-scale generation use one NVIDIA A100 on Google Colab; CPU work is kept separate.
- Every long-running stage is resumable after a Colab disconnect.

## Reproducing the project

### Local development

The CPU test suite uses tiny generated databases and fake BIRD archives. It does not require BIRD, Drive, or a GPU.

```bash
git clone https://github.com/selimsidan/generate-then-judge-sql.git
cd generate-then-judge-sql
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
pytest
```

### Colab experiment sequence

The numbered notebooks are the reproducible experiment log. They contain setup and package calls; the implementation
lives in `src/effsql/`.

| Phase | Notebooks | What they reproduce |
|---|---|---|
| Data and candidate pool | `00`, `10`, `11` | Stage BIRD, generate and execute queries, build the pool, cost-guided search |
| Supervised fine-tuning | `20`-`28` | Four matched LoRA SFT arms, evaluation, tag sweep, method selection |
| DPO, RL, and references | `30`-`37` | DPO, execution-reward RL, efficiency phase, published baselines |
| Cost-first study | `70`-`77` | Full search, on-policy pairs, DPO/RL continuations, efficiency ablations |
| Generate then judge | `80`-`86` | Judge training, candidates, execution, voting, latency, result-aware judge |
| Final ablations | `87`, `88` | Component and verifier ablations, sample-count and error analyses |
| Interactive demo | `90` | End-to-end system on BIRD dev or a new question |

The main command groups are:

```bash
effsql ...                    # data, generation, execution, pools, evaluation
python -m effsql.train ...    # SFT, DPO, RL, prediction, model selection
python -m effsql.judge ...    # judge data, training, scoring, execution, voting, latency
python -m effsql.ablate ...   # final tables and analyses from saved artifacts
```

### Data and storage

Official BIRD archives and all generated artifacts stay out of Git. On Colab they live under
`MyDrive/586/effsql/`; databases are extracted to local disk before execution. The configured paths and expected BIRD
layout are in [`configs/paths.yaml`](configs/paths.yaml).

## Demo

[Open notebook 90 in Colab](https://colab.research.google.com/github/selimsidan/generate-then-judge-sql/blob/main/notebooks/90_demo.ipynb),
choose a BIRD dev database, and either select an example or ask a new question with an optional hint. The interface
shows the chosen SQL and result, every candidate query, what it returned, the judge's score, its result-group vote,
and the time spent in each stage.

- **L4 or A100:** loads the same 16-bit base model used for the reported results.
- **T4:** loads Qwen's 4-bit (AWQ) release of the base model so the demo fits on a free GPU; answers can differ slightly.
- **Before the public adapters are pinned:** set `ADAPTERS = "drive"` in the notebook and use the experiment artifacts.

The demo and the latency benchmark both use `effsql.answer.System`, so the measured path is the path shown in the UI.

## Repository map

| Path | Purpose |
|---|---|
| `src/effsql/data/` | BIRD loading, validation, staging, and schema rendering |
| `src/effsql/exec/`, `measure/` | Safe execution, result comparison, query cost, EX, VES, and R-VES |
| `src/effsql/gen/`, `pool/` | Sampling, rewriting, search, quality checks, and executed candidate pools |
| `src/effsql/train/` | SFT, DPO, RL, data construction, prediction, and model selection |
| `src/effsql/judge/` | Judge data, model, training, candidate scoring, voting, and latency |
| `src/effsql/answer.py` | The complete generate-run-judge-select path for one question |
| `src/effsql/app.py` | Gradio demo and public artifact preparation |
| `src/effsql/ablate.py` | Reproducible ablation tables and saved-output analyses |
| `configs/` | Versioned model, prompt, training, judge, evaluation, and demo settings |
| `notebooks/` | Numbered Colab entry points for every experiment |
| `tests/` | CPU tests with synthetic databases and fake BIRD data |

## Limitations

- The reported study is on BIRD and SQLite; results may not transfer directly to other database engines or schemas.
- The system uses answer-time compute: up to 17 queries are generated and each distinct query is executed.
- Execution feedback catches failures and empty results well, but plausible wrong results remain difficult to verify.
- The reported model uses 16-bit weights on an L4 or A100. The 4-bit T4 demo is a convenience mode, not the reported
  experimental setting.
- The public adapter release is still pending.

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

Built with [BIRD](https://bird-bench.github.io/),
[Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct),
[vLLM](https://github.com/vllm-project/vllm), [PEFT](https://github.com/huggingface/peft), and
[sqlglot](https://github.com/tobymao/sqlglot).
