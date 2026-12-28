"""
InferGate Native Format Adapters for vLLM, SGLang, and GuideLLM.

Automatically converts raw JSON benchmark outputs from:
1. vllm bench serve (benchmark_serving.py)
2. sglang.bench_serving
3. GuideLLM / OpenAI standard traces
into the canonical InferGate trace format.
"""

from typing import Dict, Any, List

def normalize_trace(raw_data: Any) -> Dict[str, Any]:
    """
    Auto-detect and convert incoming data into canonical InferGate format:
    {
      "metadata": { ... },
      "requests": [
        {"ttft_ms": float, "tpot_ms": float, "e2e_latency_ms": float, "token_count": int, "status_code": 200}
      ]
    }
    """
    if not isinstance(raw_data, dict):
        raise ValueError("Trace data must be a JSON object")

    # 1. Already native InferGate format
    if "requests" in raw_data and isinstance(raw_data["requests"], list):
        # Validate format
        return raw_data

    requests: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = raw_data.get("metadata", {})

    # 2. vLLM benchmark_serving.py output format
    # Typical schema: {"itls": [...], "ttfts": [...], "latencies": [...], "generated_tokens": [...], ...}
    # Or detailed per-request records: {"requests": [...]} or {"results": [{"ttft": ..., "latency": ...}]}
    if "ttfts" in raw_data and isinstance(raw_data["ttfts"], list):
        metadata["detected_format"] = "vllm_bench_serve_arrays"
        ttfts = raw_data.get("ttfts", [])
        latencies = raw_data.get("latencies", [])
        itls = raw_data.get("itls", [])  # Inter-token latencies (often average TPOT)
        tokens = raw_data.get("generated_tokens", [])

        n = len(ttfts)
        for i in range(n):
            ttft = ttfts[i] * 1000.0 if max(ttfts or [0]) < 50.0 else ttfts[i]  # seconds to ms if <50s
            e2e = latencies[i] * 1000.0 if i < len(latencies) and max(latencies or [0]) < 300.0 else (latencies[i] if i < len(latencies) else 0.0)
            tpot = itls[i] * 1000.0 if i < len(itls) and max(itls or [0]) < 10.0 else (itls[i] if i < len(itls) else 0.0)
            tok = tokens[i] if i < len(tokens) else 1

            requests.append({
                "ttft_ms": round(float(ttft), 2),
                "tpot_ms": round(float(tpot), 2),
                "e2e_latency_ms": round(float(e2e), 2),
                "token_count": int(tok),
                "status_code": 200
            })
        return {"metadata": metadata, "requests": requests}

    # 3. sglang.bench_serving output format
    # Typical schema: {"bench_results": [{"ttft": 0.12, "latency": 1.05, "output_len": 40}, ...]}
    if "bench_results" in raw_data and isinstance(raw_data["bench_results"], list):
        metadata["detected_format"] = "sglang_bench_serving"
        for item in raw_data["bench_results"]:
            ttft = item.get("ttft", 0.0)
            e2e = item.get("latency", 0.0)
            # convert s to ms if small
            ttft_ms = ttft * 1000.0 if ttft < 50.0 else ttft
            e2e_ms = e2e * 1000.0 if e2e < 300.0 else e2e
            tokens = item.get("output_len", item.get("output_tokens", 1))
            tpot_ms = (e2e_ms - ttft_ms) / max(tokens - 1, 1) if tokens > 1 else ttft_ms

            requests.append({
                "ttft_ms": round(float(ttft_ms), 2),
                "tpot_ms": round(float(tpot_ms), 2),
                "e2e_latency_ms": round(float(e2e_ms), 2),
                "token_count": int(tokens),
                "status_code": item.get("status_code", 200)
            })
        return {"metadata": metadata, "requests": requests}

    # 4. GuideLLM benchmarks.json report format
    # Typical schema: {"benchmarks": [{"requests": {"successful": [{"timings": {...}, ...}]}}]}
    if "benchmarks" in raw_data and isinstance(raw_data["benchmarks"], list):
        metadata["detected_format"] = "guidellm_benchmarks_report"
        for bm in raw_data["benchmarks"]:
            req_breakdown = bm.get("requests", {})
            successful = req_breakdown.get("successful", []) if isinstance(req_breakdown, dict) else []
            for req in successful:
                # Handle either GenerativeRequestStats object or simplified mapping
                timings = req.get("timings", {})
                ttft_s = timings.get("time_to_first_token", req.get("time_to_first_token", 0.0))
                e2e_s = timings.get("request_latency", req.get("request_latency", 0.0))
                tpot_s = timings.get("time_per_output_token", req.get("time_per_output_token", 0.0))
                tokens = req.get("output_tokens", req.get("tokens", 1))

                ttft_ms = ttft_s * 1000.0 if ttft_s < 50.0 else ttft_s
                e2e_ms = e2e_s * 1000.0 if e2e_s < 300.0 else e2e_s
                tpot_ms = tpot_s * 1000.0 if tpot_s < 10.0 else tpot_s

                requests.append({
                    "ttft_ms": round(float(ttft_ms), 2),
                    "tpot_ms": round(float(tpot_ms), 2),
                    "e2e_latency_ms": round(float(e2e_ms), 2),
                    "token_count": int(tokens),
                    "status_code": 200
                })
        if requests:
            return {"metadata": metadata, "requests": requests}

    # 5. Generic results array
    if "results" in raw_data and isinstance(raw_data["results"], list):
        metadata["detected_format"] = "generic_results_list"
        for item in raw_data["results"]:
            ttft = item.get("ttft_ms", item.get("ttft", 0.0))
            tpot = item.get("tpot_ms", item.get("tpot", item.get("itl_ms", 0.0)))
            e2e = item.get("e2e_latency_ms", item.get("latency", item.get("latency_ms", 0.0)))
            tokens = item.get("token_count", item.get("tokens", 1))

            requests.append({
                "ttft_ms": round(float(ttft), 2),
                "tpot_ms": round(float(tpot), 2),
                "e2e_latency_ms": round(float(e2e), 2),
                "token_count": int(tokens),
                "status_code": item.get("status_code", 200)
            })
        return {"metadata": metadata, "requests": requests}

    # Fallback: cannot auto-detect
    return raw_data
