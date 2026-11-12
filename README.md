<div align="center">

# TrustRAG

### Span-Level Calibrated Hallucination Detection for Retrieval-Augmented Generation

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![ICAC 2026](https://img.shields.io/badge/ICAC%202026-Accepted-success)
![Licence](https://img.shields.io/badge/licence-academic-blue)

SLIIT · IT4010 Research Project (CDAP) · Research group: CoEAI

**Team** — Wimukthi Gunarathna · Sadini Wanniarachchi · Sakindu Rathnasiri · Sivakumar Ranya
**Supervisor** — Mr. Samadhi Rathnayaka

</div>

---

## Contents

- [Why TrustRAG](#why-trustrag)
- [What it returns](#what-it-returns)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [The data contract](#the-data-contract)
- [Data](#data)
- [Baseline](#baseline)
- [Paper](#paper)
- [Licence](#licence)

---

## Why TrustRAG

Retrieval-augmented generation still hallucinates. RAGTruth reports that **43.1%**
of responses from six leading LLMs contained unsupported content *even when the
relevant context was supplied*.

The tools built to catch this fall short in two different ways:

- **Aggregate scorers** return one number per answer. A reviewer learns an answer
  is "0.62 faithful" but not *which words* to distrust.
- **Span-level detectors** do point at the words, but emit **uncalibrated**
  probabilities with **no statistical guarantee** — a reported 0.8 may be right
  far less than 80% of the time.

TrustRAG attaches to any RAG pipeline and fixes both: it localises the
hallucination, calibrates the confidence, and wraps a **distribution-free
coverage guarantee** around the decision.

## What it returns

For every predicted span, TrustRAG returns three things:

| | Output | Meaning |
|---|---|---|
| **Where** | token-level span | the exact words that are unsupported |
| **How sure** | calibrated probability | a confidence you can read at face value |
| **What to do** | `flag` / `abstain` / `pass` | a conformal decision at a chosen risk level |

The decision carries a guarantee: at risk level `α`, the true label lies in the
returned set with probability at least `1 − α`, assuming only that the calibration
and run-time data are exchangeable.

## How it works

The pipeline is three ordinary stages — a token classifier, a two-parameter
recalibration map, and a split-conformal threshold. What matters is the **unit**
each stage works on, and that the calibration split never touches training.

```mermaid
flowchart TD
    A["Question + retrieved context + generated answer"] --> B["ModernBERT token classifier"]
    B --> C["BIO decode into predicted spans"]
    C --> D["Span score = mean of token probabilities"]
    D --> E["Post-hoc calibration (Platt)"]
    E --> F["Split-conformal threshold at risk level alpha"]
    F --> G{"Prediction set"}
    G -->|positive only| H["FLAG"]
    G -->|supported only| I["PASS"]
    G -->|both or empty| J["ABSTAIN - route to a human"]

    K["Held-out calibration split (never trained on)"] -.fits map + threshold.-> E
    K -.-> F
```

The three-way decision read directly off the conformal set:

```mermaid
flowchart LR
    S["Conformal set for a span"] --> A1{"Which labels survive?"}
    A1 -->|hallucinated only| F["FLAG: underline it"]
    A1 -->|supported only| P["PASS: leave it"]
    A1 -->|both, or neither| R["ABSTAIN: a reviewer decides"]
```

Four components build on the shared contract:

| | Component | What it does |
|---|---|---|
| **C1** | Span detector | ModernBERT token classification, fine-tuned on RAGTruth |
| **C2** | Calibration + conformal | Platt / isotonic recalibration, split conformal, flag / abstain / pass |
| **C3** | Error taxonomy | typed conformal over the kind of error |
| **C4** | Attribution | retrieval-evidence alignment |

## Results

Every number below was read from a metric artefact under `results/`, written by a
run that actually executed. The web demo's placeholder scores are never reported.

**Detection — RAGTruth test split (example-level F1).** ModernBERT-base,
fine-tuned on one free-tier GPU, reproduces the equivalently sized published
baseline; the gap is inside the 0.0038 seed standard deviation.

| System | Overall | Data-to-text | QA | Summ. |
|---|:---:|:---:|:---:|:---:|
| LettuceDetect base *(reported)* | 0.7607 | 0.8789 | 0.6552 | 0.5052 |
| **TrustRAG C1 (ours)** | **0.7623** | 0.8735 | 0.6551 | 0.5199 |

**Calibration (C2).** Post-hoc recalibration cuts expected calibration error by a
factor of three and a half — and is always reported against a constant-predictor
floor, because calibration error alone cannot tell a useful detector from one that
ignores its input.

| | ECE | |
|---|:---:|---|
| Uncalibrated | 0.2293 | |
| **Calibrated** | **0.0644** | |
| Constant-base-rate floor | 0.0601 | AUROC 0.50, no information |

**Coverage (C2), in domain.** Split conformal over predicted spans; empirical
coverage sits inside the response-level bootstrap interval of the target at every
risk level.

| Miscoverage `α` | 0.05 | 0.10 | 0.20 |
|---|:---:|:---:|:---:|
| Target | 0.950 | 0.900 | 0.800 |
| Empirical | 0.9393 | 0.8808 | 0.7858 |

**Out of distribution — RAGBench.** The honest negative result, and the point of
the study: a guarantee established on one corpus does **not** transfer. Moved
unchanged to RAGBench, detection falls to **0.1861** example-level F1 — below the
0.2487 of a classifier that flags everything — and coverage falls to **0.7372**
against a 0.900 target. Neither label-shift nor covariate-shift reweighting repairs
it; recalibrating on about **twenty-five** labelled target responses does.

> **Status.** The research pipeline is complete and evaluated across all four
> components; the metric artefacts are tracked under `results/` and the final
> figures under `paper/figures/`. The **C1 + C2** study was accepted at
> **ICAC 2026**. The interactive web app defaults to a placeholder detector so the
> test suite and a plain `uvicorn` start never trigger a 1.6 GB model download; the
> real detector is served by setting `TRUSTRAG_DETECTOR=lettucedetect`.

## Repository layout

```
src/common/schema.py       the shared JSON contract - every component speaks this
src/c1_detector/           download, label parsing, offset validation, BIO, training, eval
src/c2_calibration/        temperature / Platt / isotonic, ECE, split conformal
src/c3_explanation/        error taxonomy and typed conformal
src/c4_attribution/        evidence alignment
backend/app/main.py        FastAPI: /api/health, /api/analyze, /api/example
backend/app/services/      detector implementations (placeholder + real)
frontend/src/types.ts      TypeScript mirror of schema.py - keep in sync
notebooks/                 thin Kaggle notebooks: clone, install, call src/
eval/                      evaluation entry points
results/                   metric JSON per component (tracked)
paper/figures/             final figures (tracked)
configs/                   training configs
```

`results/` keeps the small metric JSON each run wrote; the heavy material — raw
probability dumps, checkpoints, `*.npy`, logs, regenerated PNGs, and any scratch
file whose name starts with an underscore — is gitignored. Report tables are
regenerated from the JSON, so the generator is tracked and its output is not.

## Getting started

**Requirements:** Python 3.11 · Node.js 20+ · a CUDA GPU is optional locally
(training targets Kaggle P100 / T4).

**Setup**

```powershell
git clone https://github.com/Wimukthi316/TrustRAG.git
cd TrustRAG

powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\setup_frontend.ps1

copy .env.example .env    # then fill in HF_TOKEN and WANDB_API_KEY
```

**Run**

```powershell
# terminal 1 - API on :8000
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000

# terminal 2 - UI on :5173
cd frontend
npm run dev
```

Open <http://localhost:5173> and click **Load example**.
API docs: <http://127.0.0.1:8000/docs>.
To serve the real detector instead of the placeholder, set
`TRUSTRAG_DETECTOR=lettucedetect` before starting uvicorn.

**Test**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## The data contract

`src/common/schema.py` defines `Span` and `AnalysisResult`. C1 fills the detection
fields, C2 the calibration and conformal fields, C3 and C4 theirs. Unset fields are
`null` and the UI degrades gracefully, so components ship independently.

`frontend/src/types.ts` mirrors it by hand — **change both in the same commit.**
Validators enforce that `answer[start:end] == span.text` and that no span runs past
the end of the answer, which catches offset-mapping errors early.

## Data

Neither dataset is committed; `data/` is gitignored.

- **RAGTruth** — Niu et al., ACL 2024, arXiv:2401.00396, MIT licence. 2,965
  instances, 17,790 responses, 14,289 human-annotated hallucination spans. Used for
  span supervision.
- **RAGBench** — arXiv:2407.11005, CC-BY-4.0, `rungalileo/ragbench`. Used only as an
  out-of-distribution test set.

**Preparing RAGTruth**

```powershell
.\.venv\Scripts\python.exe -m src.c1_detector.download_ragtruth
.\.venv\Scripts\python.exe -m src.c1_detector.build_examples
.\.venv\Scripts\python.exe -m src.c1_detector.inspect_examples --n 10 --with-spans
```

`build_examples` reproduces the published RAGTruth statistics table and prints ours
beside theirs; if any bucket disagrees, the join or the label parsing is wrong and
nothing downstream can be trusted. Verified 2026-08-11: all 20 cells reproduce
exactly, no label fails to slice out its own text, and 14,162 non-overlapping spans
remain. Training uses `max_length=3072`; the longest sequence is 2,628 tokens, so
nothing is truncated.

## Baseline

`KRLabsOrg/lettucedect-large-modernbert-en-v1` — 79.22% example-level F1 as reported
by its authors. Note the model ID is spelled "lettucedect".

## Paper

The C1 + C2 study, *Span-Level Hallucination Detection with Conformal Coverage
Guarantees for Retrieval-Augmented Generation*, was accepted at **ICAC 2026**.
Every reported figure traces to a metric artefact in `results/`.

## Licence

Academic project. Datasets and pretrained models retain their own licences.
