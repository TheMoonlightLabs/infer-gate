import time
import json
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional, Generator

def probe_stream_openai(
    base_url: str,
    model: str,
    prompt: str,
    api_key: Optional[str] = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    timeout_s: float = 30.0
) -> Dict[str, Any]:
    """
    Execute an open-loop streaming probe to an OpenAI-compatible /v1/chat/completions endpoint.
    Accurately records wire-level timestamps:
    - send_time
    - first_chunk_time -> TTFT
    - subsequent token arrival timestamps -> ITL / TPOT
    - end_time -> E2E latency
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream"
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    
    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    token_timestamps: List[float] = []
    tokens: List[str] = []
    status_code = 0
    error_msg = None
    
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            status_code = response.status
            buffer = ""
            for raw_line in response:
                line = raw_line.decode("utf-8")
                now = time.perf_counter()
                
                if line.startswith("data: "):
                    chunk_str = line[6:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content")
                            if content:
                                if t_first_token is None:
                                    t_first_token = now
                                token_timestamps.append(now)
                                tokens.append(content)
                    except json.JSONDecodeError:
                        continue
    except urllib.error.HTTPError as e:
        status_code = e.code
        error_msg = f"HTTPError {e.code}: {e.reason}"
    except Exception as e:
        status_code = 0
        error_msg = str(e)
        
    t_end = time.perf_counter()
    e2e_latency_ms = round((t_end - t_start) * 1000.0, 2)
    
    if t_first_token is not None:
        ttft_ms = round((t_first_token - t_start) * 1000.0, 2)
    else:
        ttft_ms = e2e_latency_ms
        
    # Calculate ITL (inter-token latencies) and TPOT (time per output token)
    itls_ms = []
    for i in range(1, len(token_timestamps)):
        itl = (token_timestamps[i] - token_timestamps[i-1]) * 1000.0
        itls_ms.append(round(itl, 2))
        
    token_count = len(tokens)
    decode_duration_s = (t_end - t_first_token) if (t_first_token and token_count > 1) else 0.0
    tpot_ms = round((decode_duration_s / (token_count - 1)) * 1000.0, 2) if (token_count > 1 and decode_duration_s > 0) else 0.0
    throughput_tok_s = round(token_count / decode_duration_s, 2) if (decode_duration_s > 0 and token_count > 0) else 0.0
    
    return {
        "status_code": status_code,
        "error": error_msg,
        "token_count": token_count,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_latency_ms": e2e_latency_ms,
        "throughput_tok_s": throughput_tok_s,
        "itls_ms": itls_ms
    }
