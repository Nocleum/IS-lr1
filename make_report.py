
    
  
from pathlib import Path
import json, re, pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from src.lr1.store import mlflow_setup

def read_runs():
    rows=[]
    for f in Path("runs").glob("*/results.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r=json.loads(line); r["run_id"]=f.parent.name
                if r.get("status")=="completed" and not r.get("warmup"): rows.append(r)
    return pd.DataFrame(rows)

def main():
    out=Path("reports/generated"); out.mkdir(parents=True,exist_ok=True)
    df=read_runs()
    if df.empty:
        print("Нет завершённых измерений. Сначала запустите эксперименты.")
        return
    # Keep the complete export for reproducibility, and write a compact
    # companion file with the same per-request metrics but without generated
    # response text.  This avoids very large CSV files while retaining the
    # original all_results.csv unchanged.
    df.to_csv(out/"all_results.csv", index=False)
    df.drop(columns=["text"], errors="ignore").to_csv(
        out/"all_results_no_text.csv", index=False
    )
    if "condition" in df:
        summary=df.groupby("condition").agg(
            n=("request_id","count"),prompt_tokens_median=("prompt_tokens","median"),
            output_tokens_median=("completion_tokens","median"),
            ttft_median=("ttft_s","median"),ttft_min=("ttft_s","min"),ttft_max=("ttft_s","max"),
            tpot_median=("tpot_s","median"),tpot_min=("tpot_s","min"),tpot_max=("tpot_s","max"),
            e2e_median=("e2e_s","median"),e2e_min=("e2e_s","min"),e2e_max=("e2e_s","max"))
        summary.to_csv(out/"condition_summary.csv")
        # Conditions are strings (e.g. "prompt_tokens=16384"), so the
        # groupby result is lexicographically sorted by default.  Parse the
        # requested length and sort numerically before drawing the connected
        # median/error-bar points; otherwise 16384 is placed between 1024 and 256.
        e1=summary[
            summary.index.astype(str).str.fullmatch(r"prompt_tokens=\d+")
        ].copy()
        if len(e1):
            e1["requested_prompt_tokens"] = [
                int(re.fullmatch(r"prompt_tokens=(\d+)", str(condition)).group(1))
                for condition in e1.index
            ]
            e1 = e1.sort_values("requested_prompt_tokens", kind="stable")
            e1.to_csv(out/"exp1_ttft_summary.csv")
            x=e1["requested_prompt_tokens"].to_numpy(dtype=int)
            y=e1.ttft_median.to_numpy(dtype=float)
            yerr=np.vstack([
                (e1.ttft_median-e1.ttft_min).to_numpy(dtype=float),
                (e1.ttft_max-e1.ttft_median).to_numpy(dtype=float),
            ])
            plt.figure()
            plt.errorbar(x,y,yerr=yerr,fmt="o-",capsize=3)
            plt.xscale("log",base=2)
            plt.xticks(x, [str(v) for v in x])
            plt.xlabel("Input prompt length (requested book tokens)")
            plt.ylabel("TTFT, s"); plt.title("Experiment 1: prompt length vs TTFT")
            plt.tight_layout(); plt.savefig(out/"exp1_ttft.png",dpi=160); plt.close()
        e2=summary[summary.index.astype(str).str.startswith("output_tokens=")]
        if len(e2):
            x=np.array([int(str(i).split("=")[1]) for i in e2.index]); y=e2.e2e_median.to_numpy()
            slope,intercept=np.polyfit(x,y,1)
            plt.figure(); plt.scatter(x,y); xx=np.linspace(x.min(),x.max(),100); plt.plot(xx,intercept+slope*xx)
            plt.xlabel("Requested output tokens"); plt.ylabel("E2E, s")
            plt.title(f"Experiment 2: E2E vs output length (slope={slope:.5f}s/token)")
            plt.tight_layout(); plt.savefig(out/"exp2_e2e.png",dpi=160); plt.close()
            (out/"exp2_linear_fit.json").write_text(json.dumps({"intercept_s":float(intercept),"slope_s_per_token":float(slope)},indent=2))
    load=[]
    for f in Path("runs").glob("*/load_level_*.json"):
        x=json.loads(f.read_text()); x["run_id"]=f.parent.name; load.append(x)
    if load:
        ld=pd.DataFrame(load).sort_values("concurrency")
        ld.to_csv(out/"exp3_load_summary.csv",index=False)
        fig,ax=plt.subplots(); ax.plot(ld.output_tokens_per_s,ld.ttft_p90_s,marker="o")
        for _,r in ld.iterrows(): ax.annotate(str(int(r.concurrency)),(r.output_tokens_per_s,r.ttft_p90_s))
        ax.set_xlabel("Output throughput, tokens/s"); ax.set_ylabel("TTFT p90, s")
        ax.set_title("Experiment 3: throughput-latency"); fig.tight_layout()
        fig.savefig(out/"exp3_throughput_latency.png",dpi=160); plt.close(fig)
    mlflow_setup()
    print(f"Generated report artifacts: {out}")

if __name__=="__main__": main()

