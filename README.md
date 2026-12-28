# InferGate: Fail-Closed Inference SLO Regression Gate & Trace Diff Analyzer

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org/)
[![SLA](https://app-radar.sorcora.com/badge.svg?url=https%3A%2F%2Fan-maya-infergate.moonlightlabs.workers.dev%2Fhealth)](https://app-radar.sorcora.com/)
[![Uptime](https://healthchecks.io/b/2/e1f0ea8e-3030-46dd-9ad2-8b659b2f6b90.svg)](https://healthchecks.io)

**InferGate** is a statistically rigorous, fail-closed CI regression gate and trace diff analyzer for LLM inference serving (vLLM, SGLang, Ollama, TGI, and OpenAI-compatible gateways).

It solves the critical post-run verification bottleneck: **Did an engine upgrade, quantization pass, or server flag regress latency SLOs beyond noise, or is it just warm-up/sampling variance?**

## Key Capabilities

1. **Wire-Level Open-Loop Streaming Prober:** Measures true client-side Time To First Token (TTFT), Inter-Token Latencies (ITL/TPOT), and streaming throughput without closed-loop coordinated omission.
2. **Statistically Rigorous Diffing:** Uses non-parametric **Mann-Whitney U tests** and **Bootstrap Confidence Intervals** (95% CI) over tail percentiles (P50, P90, P95, P99) to verify true distribution shifts.
3. **Joint Goodput@SLO Attainment:** Measures the exact percentage of requests meeting all configured latency objectives (TTFT SLO, TPOT SLO, E2E Latency SLO) and HTTP 200 status.
4. **Deterministic Fail-Closed CI Exit Codes:** Returns `exit 0` on passing gate, `exit 1` on latency/Goodput SLO regression, and `exit 2` on invalid schemas or malformed inputs.
5. **Zero Heavy Dependencies:** Core prober and statistical diff engine rely solely on Python standard library (`math`, `random`, `urllib`).

---

## GitHub Action Integration (Drop-in CI Gate)

Add InferGate directly into your GitHub Actions workflow in 60 seconds with zero boilerplate:

```yaml
- name: Evaluate Inference SLO Regression Gate
  uses: TheMoonlightLabs/infer-gate@master
  with:
    baseline: 'artifacts/baseline_vllm.json'
    candidate: 'artifacts/candidate_vllm.json'
    ttft-slo-ms: '250'
    tpot-slo-ms: '35'
    max-ttft-regress-pct: '10.0'
    min-goodput: '0.95'
```

InferGate auto-detects native trace formats from:
- `vllm bench serve` (`benchmark_serving.py` output JSON)
- `sglang.bench_serving` (raw result JSON)
- Native InferGate open-loop JSON traces

---

## Installation

```bash
git clone https://github.com/TheMoonlightLabs/infer-gate.git
cd infer-gate
pip install -e .
```

---

## Quickstart & CLI Usage

### 1. Diff Two Benchmark Runs (CI Regression Gate)

Compare a candidate benchmark run against a known baseline:

```bash
infergate diff \
  --baseline baseline_vllm_v0.6.2.json \
  --candidate candidate_vllm_v0.6.3.json \
  --max-ttft-regress-pct 10.0 \
  --max-tpot-regress-pct 10.0 \
  --ttft-slo-ms 250 \
  --tpot-slo-ms 35 \
  --min-goodput 0.95 \
  --format markdown \
  --output pr_comment.md
```

If candidate P95 TTFT regresses by >10% with statistical significance ($p < 0.05$) or Goodput drops below 95%, `infergate` exits with status `1`, failing your CI pipeline before deployment.

### 2. Live Open-Loop Wire Probe

Probe an active OpenAI-compatible inference server to record ground-truth SSE latencies:

```bash
infergate probe \
  --url http://localhost:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompt "Explain Amdahl's Law in two concise sentences." \
  --max-tokens 128
```

Output:
```
✅ Open-Loop Probe Completed Successfully:
  - Status: 200
  - Tokens: 48
  - TTFT: 142.3 ms
  - TPOT: 18.6 ms/tok
  - Throughput: 53.76 tok/s
  - E2E Latency: 1016.5 ms
```

### 3. Trace Summary

```bash
infergate summary baseline_vllm_v0.6.2.json
```

---

## Native Formats Supported

InferGate automatically detects and ingests outputs from major inference evaluation frameworks without manual data conversions:
- **GuideLLM Reports:** Native ingestion of `benchmarks.json` report schemas (`vllm-project/guidellm`).
- **vLLM Benchmark Serving:** Array formats produced by `vllm bench serve` / `benchmark_serving.py` (`ttfts`, `itls`, `latencies`, `generated_tokens`).
- **SGLang Serving Benchmarks:** Standard records emitted by `sglang.bench_serving` (`bench_results`).
- **Canonical OpenAI Traces:** Wire-level streaming timestamp arrays.

---

## GitHub Actions Drop-in CI Action

Use InferGate directly in your GitHub Actions workflows with zero installation boilerplate:

```yaml
name: Inference Serving SLO Gate
on: [pull_request]

jobs:
  slo-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Evaluate Inference SLO Regression
        uses: TheMoonlightLabs/infer-gate@master
        with:
          baseline: '.ci/benchmarks/baseline_guidellm.json'
          candidate: 'latest_run.json'
          ttft-slo-ms: '250'
          tpot-slo-ms: '35'
          max-ttft-regress-pct: '10.0'
          min-goodput: '0.95'
```

---

## Machine-Readable Contract & Open-Source

InferGate implements the [Agent-Net OpenAPI / SKILL Standard](SKILL.md) and exposes clean structured JSON reports alongside Markdown summaries.

License: Apache-2.0
