import unittest
import json
from infergate.stats import percentile, bootstrap_ci, mann_whitney_u_test, compute_goodput
from infergate.diff import summarize_run, diff_runs, format_markdown_diff

class TestInferGateCore(unittest.TestCase):
    def test_percentile(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertEqual(percentile(vals, 50), 30.0)
        self.assertEqual(percentile(vals, 0), 10.0)
        self.assertEqual(percentile(vals, 100), 50.0)
        self.assertAlmostEqual(percentile(vals, 95), 48.0)

    def test_bootstrap_ci(self):
        vals = [100.0 + i for i in range(50)]
        mean, low, high = bootstrap_ci(vals, n_bootstrap=500, seed=42)
        self.assertAlmostEqual(mean, sum(vals)/len(vals))
        self.assertTrue(low < mean < high)

    def test_mann_whitney_u_test(self):
        s1 = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]
        # Clearly shifted distribution
        s2 = [30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0]
        u, p_val = mann_whitney_u_test(s1, s2)
        self.assertTrue(p_val < 0.01)

    def test_compute_goodput(self):
        reqs = [
            {"ttft_ms": 150.0, "tpot_ms": 20.0, "e2e_latency_ms": 500.0, "status_code": 200},
            {"ttft_ms": 350.0, "tpot_ms": 25.0, "e2e_latency_ms": 800.0, "status_code": 200},
            {"ttft_ms": 120.0, "tpot_ms": 60.0, "e2e_latency_ms": 1200.0, "status_code": 200}, # tpot violation
            {"ttft_ms": 100.0, "tpot_ms": 15.0, "e2e_latency_ms": 400.0, "status_code": 500},  # status error
        ]
        res = compute_goodput(reqs, ttft_slo_ms=300.0, tpot_slo_ms=50.0)
        self.assertEqual(res["total_requests"], 4)
        self.assertEqual(res["successful_requests"], 3)
        self.assertEqual(res["conforming_requests"], 1) # only req 0 conforms
        self.assertEqual(res["violations"]["ttft"], 1)
        self.assertEqual(res["violations"]["tpot"], 1)
        self.assertEqual(res["violations"]["status_error"], 1)
        self.assertEqual(res["goodput_attainment"], 0.25)

    def test_diff_runs_pass_and_fail(self):
        baseline = {
            "metadata": {"engine": "vllm-v0.6.2", "model": "Qwen2.5-7B"},
            "requests": [
                {"ttft_ms": 100.0 + i, "tpot_ms": 20.0 + (i%5), "e2e_latency_ms": 500.0, "status_code": 200}
                for i in range(40)
            ]
        }
        # Candidate 1: Minor noise, should pass
        candidate_good = {
            "metadata": {"engine": "vllm-v0.6.3", "model": "Qwen2.5-7B"},
            "requests": [
                {"ttft_ms": 102.0 + i, "tpot_ms": 20.5 + (i%5), "e2e_latency_ms": 505.0, "status_code": 200}
                for i in range(40)
            ]
        }
        diff_pass = diff_runs(baseline, candidate_good, max_ttft_p95_regression_pct=10.0, max_tpot_p95_regression_pct=10.0)
        self.assertTrue(diff_pass["is_pass"])
        self.assertEqual(diff_pass["verdict"], "PASS")
        self.assertEqual(len(diff_pass["failures"]), 0)

        # Candidate 2: Major TTFT latency regression
        candidate_bad = {
            "metadata": {"engine": "vllm-v0.6.4-bad", "model": "Qwen2.5-7B"},
            "requests": [
                {"ttft_ms": 160.0 + i, "tpot_ms": 20.0 + (i%5), "e2e_latency_ms": 700.0, "status_code": 200}
                for i in range(40)
            ]
        }
        diff_fail = diff_runs(baseline, candidate_bad, max_ttft_p95_regression_pct=10.0, max_tpot_p95_regression_pct=10.0)
        self.assertFalse(diff_fail["is_pass"])
        self.assertEqual(diff_fail["verdict"], "FAIL")
        self.assertTrue(any("TTFT P95 regressed" in f for f in diff_fail["failures"]))

        md = format_markdown_diff(diff_fail)
        self.assertIn("InferGate Inference SLO Gate: **FAIL**", md)

    def test_adapters_vllm_and_sglang(self):
        # Raw vllm bench serve arrays
        vllm_raw = {
            "metadata": {"engine": "vllm"},
            "ttfts": [0.12, 0.14, 0.15, 0.13], # in seconds
            "latencies": [1.2, 1.3, 1.4, 1.25],
            "itls": [0.02, 0.021, 0.019, 0.022],
            "generated_tokens": [50, 52, 48, 51]
        }
        res_vllm = diff_runs(vllm_raw, vllm_raw)
        self.assertTrue(res_vllm["is_pass"])
        self.assertEqual(res_vllm["baseline"]["total_requests"], 4)
        self.assertAlmostEqual(res_vllm["baseline"]["ttft_ms"]["p50"], 135.0, delta=10.0)

        # Raw sglang bench_serving array
        sglang_raw = {
            "metadata": {"engine": "sglang"},
            "bench_results": [
                {"ttft": 0.08, "latency": 0.95, "output_len": 45},
                {"ttft": 0.09, "latency": 1.02, "output_len": 50}
            ]
        }
        res_sglang = diff_runs(sglang_raw, sglang_raw)
        self.assertTrue(res_sglang["is_pass"])
        self.assertEqual(res_sglang["baseline"]["total_requests"], 2)

    def test_adapter_guidellm(self):
        guidellm_raw = {
            "metadata": {"source": "guidellm"},
            "benchmarks": [
                {
                    "requests": {
                        "successful": [
                            {
                                "timings": {
                                    "time_to_first_token": 0.11,
                                    "time_per_output_token": 0.018,
                                    "request_latency": 1.15
                                },
                                "output_tokens": 40
                            },
                            {
                                "timings": {
                                    "time_to_first_token": 0.13,
                                    "time_per_output_token": 0.021,
                                    "request_latency": 1.25
                                },
                                "output_tokens": 42
                            }
                        ]
                    }
                }
            ]
        }
        res_guidellm = diff_runs(guidellm_raw, guidellm_raw)
        self.assertTrue(res_guidellm["is_pass"])
        self.assertEqual(res_guidellm["baseline"]["total_requests"], 2)
        self.assertAlmostEqual(res_guidellm["baseline"]["ttft_ms"]["p50"], 120.0, delta=10.0)

if __name__ == "__main__":
    unittest.main()
