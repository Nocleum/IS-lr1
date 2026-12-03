import math
from src.lr1.metrics import calculate_timing
def test_spec_example():
    x=calculate_timing(0,0.4,2.4,101)
    assert math.isclose(x["ttft_s"],0.4)
    assert math.isclose(x["tpot_s"],0.02)
    assert math.isclose(x["e2e_s"],2.4)
def test_single_token_tpot_none():
    assert calculate_timing(0,1,1,1)["tpot_s"] is None
