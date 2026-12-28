import argparse
import sys
import json
from .stats import percentile, bootstrap_ci, compute_goodput
from .diff import summarize_run, diff_runs, format_markdown_diff
from .prober import probe_stream_openai

def main():
    parser = argparse.ArgumentParser(
        prog="infergate",
        description="Fail-Closed Inference SLO Regression Gate & Benchmark Trace Diff Analyzer"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Subcommand: diff
    diff_p = subparsers.add_parser("diff", help="Diff candidate benchmark against baseline and enforce SLO gate")
    diff_p.add_argument("--baseline", required=True, help="Path to baseline benchmark JSON")
    diff_p.add_argument("--candidate", required=True, help="Path to candidate benchmark JSON")
    diff_p.add_argument("--max-ttft-regress-pct", type=float, default=10.0, help="Max allowed TTFT P95 regression %% (default 10.0)")
    diff_p.add_argument("--max-tpot-regress-pct", type=float, default=10.0, help="Max allowed TPOT P95 regression %% (default 10.0)")
    diff_p.add_argument("--min-goodput", type=float, default=0.95, help="Minimum candidate Goodput attainment (default 0.95)")
    diff_p.add_argument("--ttft-slo-ms", type=float, default=None, help="TTFT SLO target in ms")
    diff_p.add_argument("--tpot-slo-ms", type=float, default=None, help="TPOT SLO target in ms")
    diff_p.add_argument("--e2e-slo-ms", type=float, default=None, help="E2E Latency SLO target in ms")
    diff_p.add_argument("--format", choices=["text", "json", "markdown"], default="text", help="Output format")
    diff_p.add_argument("--output", help="Optional output file for markdown or JSON")
    
    # Subcommand: summary
    sum_p = subparsers.add_parser("summary", help="Summarize a single benchmark trace")
    sum_p.add_argument("trace", help="Path to trace JSON")
    sum_p.add_argument("--format", choices=["text", "json"], default="text", help="Output format")
    
    # Subcommand: probe
    probe_p = subparsers.add_parser("probe", help="Run a live open-loop streaming probe against an OpenAI-compatible endpoint")
    probe_p.add_argument("--url", required=True, help="Base URL of OpenAI-compatible inference server (e.g. http://localhost:8000)")
    probe_p.add_argument("--model", required=True, help="Model name (e.g. Qwen/Qwen2.5-7B-Instruct)")
    probe_p.add_argument("--prompt", default="Explain Amdahl's Law in two concise sentences.", help="Prompt text")
    probe_p.add_argument("--api-key", default=None, help="Optional API key")
    probe_p.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    probe_p.add_argument("--format", choices=["text", "json"], default="text", help="Output format")
    
    args = parser.parse_args()
    
    if args.command == "diff":
        try:
            with open(args.baseline, "r") as f:
                base_data = json.load(f)
            with open(args.candidate, "r") as f:
                cand_data = json.load(f)
        except Exception as e:
            sys.stderr.write(f"Error reading JSON files: {e}\n")
            sys.exit(2)
            
        slo_config = {}
        if args.ttft_slo_ms is not None:
            slo_config["ttft_slo_ms"] = args.ttft_slo_ms
        if args.tpot_slo_ms is not None:
            slo_config["tpot_slo_ms"] = args.tpot_slo_ms
        if args.e2e_slo_ms is not None:
            slo_config["e2e_slo_ms"] = args.e2e_slo_ms
            
        diff_res = diff_runs(
            base_data,
            cand_data,
            max_ttft_p95_regression_pct=args.max_ttft_regress_pct,
            max_tpot_p95_regression_pct=args.max_tpot_regress_pct,
            min_goodput_attainment=args.min_goodput,
            slo_config=slo_config
        )
        
        md_text = format_markdown_diff(diff_res)
        
        if args.format == "json":
            out_str = json.dumps(diff_res, indent=2)
            print(out_str)
        elif args.format == "markdown":
            out_str = md_text
            print(out_str)
        else: # text
            print("==================================================")
            print(f" InferGate Inference SLO Gate: {diff_res['verdict']}")
            print("==================================================")
            print(f"TTFT P95: {diff_res['baseline']['ttft_ms']['p95']}ms -> {diff_res['candidate']['ttft_ms']['p95']}ms ({diff_res['ttft_p95_delta_pct']:+}%, p={diff_res['ttft_mann_whitney_p']})")
            print(f"TPOT P95: {diff_res['baseline']['tpot_ms']['p95']}ms -> {diff_res['candidate']['tpot_ms']['p95']}ms ({diff_res['tpot_p95_delta_pct']:+}%, p={diff_res['tpot_mann_whitney_p']})")
            print(f"Goodput Attainment: {diff_res['candidate']['goodput']['goodput_attainment']*100:.1f}%")
            if diff_res["failures"]:
                print("\nFAILURES:")
                for f in diff_res["failures"]:
                    print(f"  - {f}")
            out_str = md_text
            
        if args.output:
            with open(args.output, "w") as f:
                f.write(out_str)
                
        # Exit code 0 on PASS, 1 on regression/failure
        sys.exit(0 if diff_res["is_pass"] else 1)
        
    elif args.command == "summary":
        try:
            with open(args.trace, "r") as f:
                data = json.load(f)
        except Exception as e:
            sys.stderr.write(f"Error reading JSON file: {e}\n")
            sys.exit(2)
            
        summary = summarize_run(data)
        if args.format == "json":
            print(json.dumps(summary, indent=2))
        else:
            print(f"Total Requests: {summary['total_requests']}")
            print(f"TTFT (ms): P50={summary['ttft_ms']['p50']}, P95={summary['ttft_ms']['p95']}, 95% CI={summary['ttft_ms']['ci_95']}")
            print(f"TPOT (ms): P50={summary['tpot_ms']['p50']}, P95={summary['tpot_ms']['p95']}, 95% CI={summary['tpot_ms']['ci_95']}")
            print(f"E2E Latency (ms): P50={summary['e2e_latency_ms']['p50']}, P95={summary['e2e_latency_ms']['p95']}")
            print(f"Goodput Attainment: {summary['goodput']['goodput_attainment']*100:.1f}%")
        sys.exit(0)
        
    elif args.command == "probe":
        res = probe_stream_openai(
            base_url=args.url,
            model=args.model,
            prompt=args.prompt,
            api_key=args.api_key,
            max_tokens=args.max_tokens
        )
        if args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            if res["error"]:
                print(f"❌ Probe Failed: {res['error']}")
                sys.exit(1)
            print("✅ Open-Loop Probe Completed Successfully:")
            print(f"  - Status: {res['status_code']}")
            print(f"  - Tokens: {res['token_count']}")
            print(f"  - TTFT: {res['ttft_ms']} ms")
            print(f"  - TPOT: {res['tpot_ms']} ms/tok")
            print(f"  - Throughput: {res['throughput_tok_s']} tok/s")
            print(f"  - E2E Latency: {res['e2e_latency_ms']} ms")
        sys.exit(0)

if __name__ == "__main__":
    main()
