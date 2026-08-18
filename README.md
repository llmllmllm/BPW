# BPW: Bottleneck-Preserving Witnessing for LLM Serving Traces

<p align="center">
  <b>Diagnose Before You Compress: Prediction-Independent Bottleneck Witness Refinement for LLM Serving Traces</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.00423">📄 Paper</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="https://github.com/llmllmllm/BPW">💻 Code</a>
</p>

---

## Overview

Production LLM serving systems can generate millions of heterogeneous requests. Replaying the full serving trace across different system configurations is often prohibitively expensive, making **trace reduction** an important problem for system diagnosis and evaluation.

However, conventional trace reduction methods mainly focus on preserving representative workload distributions.

For bottleneck diagnosis, **representative does not necessarily mean informative**.

A rare workload may provide the only evidence exposing a scheduler, prefill, decode, or KV-cache bottleneck. Removing such workloads can produce a compact replay suite that looks statistically representative while losing the evidence required to diagnose the system.

**Bottleneck-Preserving Witnessing (BPW)** addresses this problem by reframing trace reduction as an **evidence-preservation problem**:

> Instead of asking *“Which workloads best represent the original trace?”*, BPW asks *“Which workloads must be preserved so that every important system bottleneck remains directly observable?”*

---

## Key Idea

BPW constructs compact replay suites while explicitly preserving diagnostic evidence for multiple LLM serving bottlenecks.

The framework consists of three stages:

### 1. Workload Candidate Nomination

BPW uses **response-blind workload features** together with closed source-side measurements to identify workloads that may expose different serving bottlenecks.

The current formulation considers four major bottleneck components:

* **Scheduler**
* **Prefill**
* **Decode**
* **KV-cache**

Importantly, workload nomination does not depend on target-system bottleneck predictions.

### 2. Coverage-Priority Sequence Construction

Candidate workloads are organized as reusable multi-component witnesses.

BPW prioritizes workloads that strengthen **weak or currently uncovered bottleneck dimensions**, allowing a single workload to contribute evidence to multiple system components when appropriate.

This produces an ordered replay sequence rather than merely an unordered subset.

### 3. Bottleneck Truth Verification

The final bottleneck labels are obtained **only from direct measurements on the target serving system**.

Predicted bottlenecks are never used as evaluation ground truth.

This avoids a circular evaluation problem in which the same prediction mechanism is used both to select workloads and to define whether those workloads are correct.

BPW then identifies the earliest replay prefix satisfying the required verified evidence coverage for every bottleneck component.

---

## Why BPW?

Existing trace compression approaches are often designed around statistical representativeness:

```text
Original Trace
      │
      ▼
Representative Sampling
      │
      ▼
Compact Trace
```

BPW instead focuses on diagnostic sufficiency:

```text
Original Trace
      │
      ▼
Candidate Bottleneck Witnesses
      │
      ▼
Coverage-Priority Ordering
      │
      ▼
Direct Target-System Verification
      │
      ▼
Compact + Diagnostically Reliable Replay Suite
```

The distinction matters because bottleneck-revealing workloads may be **rare and non-representative**.

Moreover, bottleneck coverage is **non-compensatory**: strong evidence for one component cannot compensate for missing evidence for another.

---

## Experimental Results

We evaluate BPW on three LLM serving trace/workload sources:

* **BurstGPT**
* **ServeGen**
* **Mooncake**

Across comparisons with **16 workload-selection policies**, BPW achieves more diagnostically reliable replay prefixes while maintaining compact workload sets.

The reported relative improvements include:

| Metric               | Relative Improvement |
| -------------------- | -------------------: |
| Mean Prefix Macro-F1 |            **+2.3%** |
| WBRC-AUC             |           **+16.3%** |

Stage-resolved and sensitivity experiments further examine the contribution and stability of the three BPW stages.

For the complete experimental protocol and results, please refer to the paper.

---

## Industry Interest

BPW has attracted interest from practitioners working on large-scale AI systems, including positive feedback from a software engineer at **Meta** regarding its perspective on reliable bottleneck identification for LLM serving.

*This reflects individual technical feedback and does not imply endorsement by Meta.*

---

## Repository Structure

```text
BPW/
├── bpw/
│   ├── __init__.py
│   ├── evidence.py
│   ├── selector.py
│   ├── gate.py
│   └── test_bpw.py
└── README.md
```

### `evidence.py`

Implements evidence construction and workload-pressure related utilities, including source-side workload characterization and component-strength estimation.

### `selector.py`

Implements BPW workload ordering and coverage-priority sequence construction.

### `gate.py`

Implements the non-compensatory quality gate and earliest verified prefix calculation.

### `test_bpw.py`

Contains small self-contained tests for important BPW properties, including deterministic workload ordering and the non-compensatory diagnostic quality gate.

---

## Core API

The public implementation currently exposes utilities including:

```python
from bpw import (
    BPWWeights,
    COMPONENTS,
    GateResult,
    earliest_quality_prefix,
    evaluate_quality_gate,
    neutral_anchor,
    normalize_workload_pressures,
    order_workloads,
    raw_workload_pressures,
    robust_component_strength,
    source_calibrated_uplift,
)
```

Two central operations are:

```python
order_workloads(...)
```

for constructing the BPW workload sequence, and

```python
evaluate_quality_gate(...)
```

for determining whether the selected replay prefix contains sufficient verified evidence across bottleneck components.

---

## Paper

**Diagnose Before You Compress: Prediction-Independent Bottleneck Witness Refinement for LLM Serving Traces**

Liming Liu, Chao Hu, Mingfei Lu, Cong Tan, Yiwei Ge, Chijin Zhou, Yongjun Xie, Runzhe Wang, Xiaohai Shi, Heyuan Shi

arXiv:2608.00423, 2026

📄 **Paper:** https://arxiv.org/abs/2608.00423

### Citation

If you find this project useful, please consider citing:

```bibtex
@article{liu2026diagnose,
  title={Diagnose Before You Compress: Prediction-Independent Bottleneck Witness Refinement for LLM Serving Traces},
  author={Liu, Liming and Hu, Chao and Lu, Mingfei and Tan, Cong and Ge, Yiwei and Zhou, Chijin and Xie, Yongjun and Wang, Runzhe and Shi, Xiaohai and Shi, Heyuan},
  journal={arXiv preprint arXiv:2608.00423},
  year={2026}
}
```

---

## Research Perspective

BPW is built around a simple principle:

> **Compression for system diagnosis should preserve evidence, not merely distribution.**

For LLM serving evaluation, a smaller replay suite is useful only when it remains capable of revealing the bottlenecks that matter.

This motivates moving from **representative trace compression** toward **diagnostically reliable workload refinement**.

---

## Contact

For questions, discussions, or potential research collaboration, please feel free to open an issue or contact the authors.

We are particularly interested in discussions around:

* LLM serving systems
* AI infrastructure
* workload characterization
* trace reduction
* bottleneck diagnosis
* reliable system evaluation
