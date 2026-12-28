import json
from typing import Dict, Any, List
from .stats import percentile, bootstrap_ci, mann_whitney_u_test, compute_goodput
from .adapters import normalize_trace

def extract_metric_series(data: Dict[str, Any], metric_name: str) -> List[float]:
    """Extract list of numbers for a metric from native InferGate trace or GuideLLM trace."""
    # Check if native infergate format
    if "requests" in data and isinstance(data["requests"], list):
        series = []
        for r in data["requests"]:
            if metric_name in r and isinstance(r[metric_name], (int, float)):
                series.append(float(r[metric_name]))
        if series:
            return series
            
    # Check if GuideLLM / raw list
    if "benchmarks" in data:
        # GuideLLM output format
        pass
        
    return []

def summarize_run(run_data: Dict[str, Any], slo_config: Dict[str, float] = None) -> Dict[str, Any]:
    """Calculate descriptive statistics, tail percentiles, and Goodput for a benchmark run."""
    slo_config = slo_config or {}
    requests = run_data.get("requests", [])
    
    ttft_list = [r["ttft_ms"] for r in requests if "ttft_ms" in r and r.get("status_code", 200) == 200]
    tpot_list = [r["tpot_ms"] for r in requests if "tpot_ms" in r and r.get("status_code", 200) == 200]
    e2e_list = [r["e2e_latency_ms"] for r in requests if "e2e_latency_ms" in r and r.get("status_code", 200) == 200]
    
    def get_stats(series: List[float]) -> Dict[str, Any]:
        if not series:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "ci_95": [0.0, 0.0]}
        mean, ci_low, ci_high = bootstrap_ci(series)
        return {
            "count": len(series),
            "mean": round(mean, 2),
            "p50": round(percentile(series, 50), 2),
            "p90": round(percentile(series, 90), 2),
            "p95": round(percentile(series, 95), 2),
            "p99": round(percentile(series, 99), 2),
            "ci_95": [round(ci_low, 2), round(ci_high, 2)]
        }
        
    goodput = compute_goodput(
        requests,
        ttft_slo_ms=slo_config.get("ttft_slo_ms"),
        tpot_slo_ms=slo_config.get("tpot_slo_ms"),
        e2e_slo_ms=slo_config.get("e2e_slo_ms")
    )
    
    return {
        "metadata": run_data.get("metadata", {}),
        "total_requests": len(requests),
        "ttft_ms": get_stats(ttft_list),
        "tpot_ms": get_stats(tpot_list),
        "e2e_latency_ms": get_stats(e2e_list),
        "goodput": goodput
    }

def diff_runs(
    baseline_data: Dict[str, Any],
    candidate_data: Dict[str, Any],
    max_ttft_p95_regression_pct: float = 10.0,
    max_tpot_p95_regression_pct: float = 10.0,
    min_goodput_attainment: float = 0.95,
    slo_config: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    Diffs candidate vs baseline run.
    Auto-detects and normalizes raw vLLM, SGLang, and GuideLLM formats.
    Evaluates fail-closed regression conditions:
    1. Candidate TTFT P95 increased by more than max_ttft_p95_regression_pct
    2. Candidate TPOT P95 increased by more than max_tpot_p95_regression_pct
    3. Candidate Goodput attainment dropped below min_goodput_attainment
    4. Statistically significant regression via Mann-Whitney U test (p < 0.05)
    """
    baseline_data = normalize_trace(baseline_data)
    candidate_data = normalize_trace(candidate_data)
    slo_config = slo_config or {}
    base_summary = summarize_run(baseline_data, slo_config)
    cand_summary = summarize_run(candidate_data, slo_config)
    
    # Extract raw series for statistical significance
    b_ttft = [r["ttft_ms"] for r in baseline_data.get("requests", []) if "ttft_ms" in r and r.get("status_code", 200) == 200]
    c_ttft = [r["ttft_ms"] for r in candidate_data.get("requests", []) if "ttft_ms" in r and r.get("status_code", 200) == 200]
    
    b_tpot = [r["tpot_ms"] for r in baseline_data.get("requests", []) if "tpot_ms" in r and r.get("status_code", 200) == 200]
    c_tpot = [r["tpot_ms"] for r in candidate_data.get("requests", []) if "tpot_ms" in r and r.get("status_code", 200) == 200]
    
    _, ttft_p_val = mann_whitney_u_test(b_ttft, c_ttft) if (b_ttft and c_ttft) else (0.0, 1.0)
    _, tpot_p_val = mann_whitney_u_test(b_tpot, c_tpot) if (b_tpot and c_tpot) else (0.0, 1.0)
    
    # Calculate percentage deltas for P95
    def calc_delta(b_val: float, c_val: float) -> float:
        if b_val <= 0:
            return 0.0
        return round(((c_val - b_val) / b_val) * 100.0, 2)
        
    ttft_p95_delta = calc_delta(base_summary["ttft_ms"]["p95"], cand_summary["ttft_ms"]["p95"])
    tpot_p95_delta = calc_delta(base_summary["tpot_ms"]["p95"], cand_summary["tpot_ms"]["p95"])
    goodput_delta = round(cand_summary["goodput"]["goodput_attainment"] - base_summary["goodput"]["goodput_attainment"], 4)
    
    failures = []
    
    # Gate 1: TTFT P95
    if ttft_p95_delta > max_ttft_p95_regression_pct and ttft_p_val < 0.05:
        failures.append(f"TTFT P95 regressed by +{ttft_p95_delta}% (limit: {max_ttft_p95_regression_pct}%, p={ttft_p_val:.4f})")
    elif ttft_p95_delta > max_ttft_p95_regression_pct:
        failures.append(f"TTFT P95 regressed by +{ttft_p95_delta}% (limit: {max_ttft_p95_regression_pct}%, p={ttft_p_val:.4f} [unconfirmed statistical shift])")
        
    # Gate 2: TPOT P95
    if tpot_p95_delta > max_tpot_p95_regression_pct and tpot_p_val < 0.05:
        failures.append(f"TPOT P95 regressed by +{tpot_p95_delta}% (limit: {max_tpot_p95_regression_pct}%, p={tpot_p_val:.4f})")
    elif tpot_p95_delta > max_tpot_p95_regression_pct:
        failures.append(f"TPOT P95 regressed by +{tpot_p95_delta}% (limit: {max_tpot_p95_regression_pct}%, p={tpot_p_val:.4f})")
        
    # Gate 3: Goodput Attainment
    cand_attainment = cand_summary["goodput"]["goodput_attainment"]
    if slo_config and cand_attainment < min_goodput_attainment:
        failures.append(f"Candidate Goodput attainment {cand_attainment*100:.1f}% below minimum required {min_goodput_attainment*100:.1f}%")
        
    is_pass = len(failures) == 0
    verdict = "PASS" if is_pass else "FAIL"
    
    return {
        "verdict": verdict,
        "is_pass": is_pass,
        "failures": failures,
        "ttft_p95_delta_pct": ttft_p95_delta,
        "ttft_mann_whitney_p": round(ttft_p_val, 4),
        "tpot_p95_delta_pct": tpot_p95_delta,
        "tpot_mann_whitney_p": round(tpot_p_val, 4),
        "goodput_attainment_delta": goodput_delta,
        "baseline": base_summary,
        "candidate": cand_summary
    }

def format_markdown_diff(diff_result: Dict[str, Any]) -> str:
    """Format diff result as a crisp Markdown PR comment for CI pipelines."""
    verdict_emoji = "✅" if diff_result["is_pass"] else "❌"
    base = diff_result["baseline"]
    cand = diff_result["candidate"]
    
    md = [
        f"### {verdict_emoji} InferGate Inference SLO Gate: **{diff_result['verdict']}**\n",
        f"| Metric | Baseline | Candidate | Delta | Significance (p) |",
        f"| :--- | :--- | :--- | :--- | :--- |",
        f"| **TTFT P50** | {base['ttft_ms']['p50']} ms | {cand['ttft_ms']['p50']} ms | {round(cand['ttft_ms']['p50'] - base['ttft_ms']['p50'], 1)} ms | - |",
        f"| **TTFT P95** | {base['ttft_ms']['p95']} ms | {cand['ttft_ms']['p95']} ms | **{diff_result['ttft_p95_delta_pct']:+}%** | p={diff_result['ttft_mann_whitney_p']} |",
        f"| **TPOT P50** | {base['tpot_ms']['p50']} ms | {cand['tpot_ms']['p50']} ms | {round(cand['tpot_ms']['p50'] - base['tpot_ms']['p50'], 1)} ms | - |",
        f"| **TPOT P95** | {base['tpot_ms']['p95']} ms | {cand['tpot_ms']['p95']} ms | **{diff_result['tpot_p95_delta_pct']:+}%** | p={diff_result['tpot_mann_whitney_p']} |",
        f"| **Goodput@SLO** | {base['goodput']['goodput_attainment']*100:.1f}% | {cand['goodput']['goodput_attainment']*100:.1f}% | {diff_result['goodput_attainment_delta']*100:+.1f}% | - |\n"
    ]
    
    if diff_result["failures"]:
        md.append("**Gate Failures:**")
        for f in diff_result["failures"]:
            md.append(f"- ❌ {f}")
        md.append("")
    else:
        md.append("🎉 All latency SLO thresholds and non-parametric stability checks satisfied.\n")
        
    return "\n".join(md)
