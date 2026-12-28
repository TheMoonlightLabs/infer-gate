import math
import random
from typing import List, Dict, Any, Tuple, Optional

def percentile(values: List[float], p: float) -> float:
    """Calculate percentile p (0 to 100) using nearest-rank or linear interpolation."""
    if not values:
        return 0.0
    sorted_v = sorted(values)
    n = len(sorted_v)
    if n == 1:
        return sorted_v[0]
    rank = (p / 100.0) * (n - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    weight = rank - lower
    return sorted_v[lower] * (1.0 - weight) + sorted_v[upper] * weight

def bootstrap_ci(values: List[float], n_bootstrap: int = 1000, ci_level: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for the mean. Returns (mean, ci_lower, ci_upper)."""
    if not values:
        return (0.0, 0.0, 0.0)
    n = len(values)
    if n == 1:
        return (values[0], values[0], values[0])
    
    rnd = random.Random(seed)
    means = []
    for _ in range(n_bootstrap):
        sample = [rnd.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)
    
    means.sort()
    lower_idx = int(((1.0 - ci_level) / 2.0) * n_bootstrap)
    upper_idx = int((1.0 - ((1.0 - ci_level) / 2.0)) * n_bootstrap)
    
    orig_mean = sum(values) / n
    ci_lower = means[max(0, lower_idx)]
    ci_upper = means[min(n_bootstrap - 1, upper_idx)]
    return (orig_mean, ci_lower, ci_upper)

def mann_whitney_u_test(sample1: List[float], sample2: List[float]) -> Tuple[float, float]:
    """
    Non-parametric Mann-Whitney U test (two-tailed) for difference in distributions.
    Returns (U_stat, p_value approximation using normal approximation for n1, n2 >= 8).
    """
    n1 = len(sample1)
    n2 = len(sample2)
    if n1 == 0 or n2 == 0:
        return (0.0, 1.0)
    
    # Combined ranked list
    combined = [(val, 1) for val in sample1] + [(val, 2) for val in sample2]
    # Sort with rank tracking, handling ties with mid-ranks
    combined.sort(key=lambda x: x[0])
    
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    
    r1 = sum(ranks[k] for k in range(len(combined)) if combined[k][1] == 1)
    u1 = r1 - (n1 * (n1 + 1)) / 2.0
    u2 = (n1 * n2) - u1
    u = min(u1, u2)
    
    # Normal approximation for p-value
    mu = (n1 * n2) / 2.0
    sigma = math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12.0)
    if sigma == 0:
        return (u, 1.0)
    
    z = (u - mu) / sigma
    # Two-tailed p-value from standard normal error function
    p_val = 2.0 * 0.5 * (1.0 + math.erf(-abs(z) / math.sqrt(2.0)))
    return (u, max(0.0, min(1.0, p_val)))

def compute_goodput(
    requests: List[Dict[str, Any]],
    ttft_slo_ms: Optional[float] = None,
    tpot_slo_ms: Optional[float] = None,
    e2e_slo_ms: Optional[float] = None
) -> Dict[str, Any]:
    """
    Computes Goodput@SLO: ratio of requests meeting ALL configured latency targets and successful.
    """
    if not requests:
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "conforming_requests": 0,
            "goodput_attainment": 0.0,
            "violations": {"ttft": 0, "tpot": 0, "e2e": 0, "status_error": 0}
        }
    
    total = len(requests)
    successful = 0
    conforming = 0
    violations = {"ttft": 0, "tpot": 0, "e2e": 0, "status_error": 0}
    
    for req in requests:
        is_ok = req.get("status_code", 200) == 200 and not req.get("error")
        if not is_ok:
            violations["status_error"] += 1
            continue
        successful += 1
        
        failed_slo = False
        if ttft_slo_ms is not None and req.get("ttft_ms", 0.0) > ttft_slo_ms:
            violations["ttft"] += 1
            failed_slo = True
        if tpot_slo_ms is not None and req.get("tpot_ms", 0.0) > tpot_slo_ms:
            violations["tpot"] += 1
            failed_slo = True
        if e2e_slo_ms is not None and req.get("e2e_latency_ms", 0.0) > e2e_slo_ms:
            violations["e2e"] += 1
            failed_slo = True
            
        if not failed_slo:
            conforming += 1
            
    attainment = (conforming / total) if total > 0 else 0.0
    return {
        "total_requests": total,
        "successful_requests": successful,
        "conforming_requests": conforming,
        "goodput_attainment": round(attainment, 4),
        "violations": violations
    }
