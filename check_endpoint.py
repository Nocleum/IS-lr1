import math
from src.lr1.metrics import calculate_timing
from src.lr1.client import sync_client, timed_chat
import yaml

def main():
    m=calculate_timing(0.0,0.4,2.4,101)
    assert math.isclose(m["ttft_s"],0.4) and math.isclose(m["tpot_s"],0.02)
    ep=yaml.safe_load(open("endpoint.yaml",encoding="utf-8"))
    c=sync_client(ep)
    msgs=[{"role":"user","content":"Print a sequence of numbers separated by spaces. Do not stop early."}]
    a=timed_chat(c,ep["model"],msgs,64,condition="sanity-64",ignore_eos=True)
    assert a["completion_tokens"]==64, f"Expected 64, got {a['completion_tokens']}"
    b=timed_chat(c,ep["model"],msgs,64,condition="repeat-a",ignore_eos=False)
    d=timed_chat(c,ep["model"],msgs,64,condition="repeat-b",ignore_eos=False)
    print({"exact_64":a["completion_tokens"],"repeat_text_equal":b["text"]==d["text"],
           "repeat_a":b["text"],"repeat_b":d["text"]})
    c.close()
if __name__=="__main__": main()
