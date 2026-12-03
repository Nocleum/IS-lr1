def calculate_timing(t0, t1, tN, output_tokens):
    ttft = t1 - t0
    tpot = (tN - t1) / (output_tokens - 1) if output_tokens > 1 else None
    return {"ttft_s": ttft, "tpot_s": tpot, "e2e_s": tN - t0}

def goodput_flag(ttft, tpot, ttft_limit=2.0, tpot_limit=0.1):
    return ttft is not None and tpot is not None and ttft <= ttft_limit and tpot <= tpot_limit
