---
name: infergate
description: Statistically rigorous fail-closed LLM inference SLO regression gate and trace diff analyzer for vLLM, SGLang, Ollama, and OpenAI-compatible gateways.
---

# InferGate CLI & Benchmark Skill

InferGate provides deterministic CI regression verification and open-loop streaming latency measurement for LLM inference serving.

## Core Capabilities
- `infergate diff --baseline <base.json> --candidate <cand.json> [--ttft-slo-ms N] [--tpot-slo-ms N] [--min-goodput 0.95]`: Diffs two runs, executes non-parametric Mann-Whitney U test, checks Goodput@SLO, and exits 0 on pass or 1 on regression.
- `infergate probe --url <endpoint> --model <model> [--prompt <text>]`: Open-loop streaming probe measuring TTFT, ITL/TPOT, and throughput.
- `infergate summary <trace.json>`: Computes tail percentiles (P50, P90, P95, P99), 95% bootstrap confidence intervals, and SLO attainment.

## File Schemas
Native InferGate JSON trace format:
```json
{
  "metadata": {"engine": "vllm-v0.6.3", "model": "Qwen2.5-7B", "timestamp": "2025-01-01T00:00:00Z"},
  "requests": [
    {"ttft_ms": 142.1, "tpot_ms": 18.5, "e2e_latency_ms": 1020.4, "token_count": 48, "status_code": 200}
  ]
}
```
