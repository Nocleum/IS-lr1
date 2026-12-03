from __future__ import annotations
import argparse, asyncio, json, statistics, time, uuid, re
from pathlib import Path
import yaml, requests, mlflow, pandas as pd
from src.lr1.config import load_cfg
from src.lr1.client import sync_client, async_client, timed_chat, async_timed_chat
from src.lr1.prompts import PromptFactory
from src.lr1.store import new_run, append_jsonl, dump, finish, mlflow_setup

def read_endpoint(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

def server_metrics(base_url):
    url = base_url.rsplit("/v1",1)[0] + "/metrics"
    try:
        r=requests.get(url,timeout=5); r.raise_for_status()
        text=r.text
        out={}
        for line in text.splitlines():
            if line.startswith("#") or not line.strip(): continue
            m=re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$",line)
            if m and (m.group(1).startswith("vllm:num_requests_waiting") or m.group(1).startswith("vllm:kv_cache_usage_perc")):
                out[m.group(1)]=float(m.group(2))
        return {"available":True,"metrics":out,"raw":text}
    except Exception as e:
        return {"available":False,"error":str(e),"metrics":{}}

def warmup(client, cfg):
    msgs=[{"role":"user","content":"Reply with one short sentence."}]
    try:
        timed_chat(client,cfg["model"],msgs,8,condition="warmup",ignore_eos=False,
                   temperature=0.0,seed=cfg["seed"])
    except Exception as e:
        raise RuntimeError(f"Warmup failed: {e}")

def run_seq(exp, cfg, endpoint, factory, d, repeats):
    client=sync_client(endpoint); records=[]
    def record_one(condition, messages, out_tokens, label, ignore=True):
        try:
            r=timed_chat(client,cfg["model"],messages,out_tokens,request_id=label,condition=condition,
                         ignore_eos=ignore,temperature=0.0,seed=cfg["seed"])
            r["warmup"]=False
            if r["completion_tokens"] != out_tokens:
                r["status"]="length_mismatch"
                r["error"]=f"expected {out_tokens}, got {r['completion_tokens']}"
            append_jsonl(d/"results.jsonl",r); records.append(r)
        except Exception as e:
            r={"request_id":label,"condition":condition,"status":"failed","error":repr(e),"warmup":False}
            append_jsonl(d/"results.jsonl",r); records.append(r)
    if exp=="exp1":
        for n in cfg["exp1"]["prompt_lengths"]:
            for i in range(repeats):
                label=f"exp1-n{n}-r{i}-{uuid.uuid4().hex[:6]}"
                record_one(f"prompt_tokens={n}",factory.messages(n,label),cfg["exp1"]["output_tokens"],label)
    elif exp=="exp1_cache":
        n=cfg["exp1"]["cache_prompt_tokens"]
        msgs=factory.cache_messages(n)
        for i in range(3):
            label=f"cache-repeat-{i}"
            record_one(f"prefix_cache_repeat={i+1}",msgs,16,label)
    elif exp=="exp2":
        n=cfg["exp2"]["prompt_tokens"]
        for out in cfg["exp2"]["output_lengths"]:
            for i in range(repeats):
                label=f"exp2-out{out}-r{i}-{uuid.uuid4().hex[:6]}"
                record_one(f"output_tokens={out}",factory.messages(n,label),out,label)
    return records

async def run_load(cfg, endpoint, factory, d):
    client=async_client(endpoint); all_records=[]
    for c in cfg["exp3"]["concurrency"]:
        total=max(cfg["exp3"]["minimum_requests"],cfg["exp3"]["requests_per_client_factor"]*c)
        queue=asyncio.Queue()
        for i in range(total): queue.put_nowait(i)
        before=server_metrics(endpoint["base_url"])
        start=time.perf_counter()
        async def worker(worker_id):
            local=[]
            while True:
                try: i=queue.get_nowait()
                except asyncio.QueueEmpty: break
                label=f"load-c{c}-i{i}-{uuid.uuid4().hex[:6]}"
                try:
                    r=await async_timed_chat(client,cfg["model"],
                        factory.messages(cfg["exp3"]["prompt_tokens"],label),
                        cfg["exp3"]["output_tokens"],label,f"concurrency={c}",
                        ignore_eos=True,temperature=0.0,seed=cfg["seed"])
                    r["warmup"]=False
                except Exception as e:
                    r={"request_id":label,"condition":f"concurrency={c}","status":"failed",
                       "error":repr(e),"warmup":False}
                append_jsonl(d/"results.jsonl",r); local.append(r); queue.task_done()
            return local
        workers=[asyncio.create_task(worker(i)) for i in range(c)]
        groups=await asyncio.gather(*workers)
        elapsed=time.perf_counter()-start
        after=server_metrics(endpoint["base_url"])
        recs=[x for g in groups for x in g]
        successful=[r for r in recs if r.get("status")=="completed"]
        for r in recs: r["level_concurrency"]=c
        output=sum(r.get("completion_tokens",0) for r in successful)
        ttft=[r["ttft_s"] for r in successful if r.get("ttft_s") is not None]
        tpot=[r["tpot_s"] for r in successful if r.get("tpot_s") is not None]
        lim=cfg["limits"]
        good=sum(r["ttft_s"]<=lim["ttft_p90_s"] and r["tpot_s"]<=lim["tpot_median_s"] for r in successful)
        level={"concurrency":c,"requested":total,"completed":len(successful),"failed":len(recs)-len(successful),
               "wall_s":elapsed,"output_tokens_per_s":output/elapsed if elapsed else None,
               "requests_per_s":len(successful)/elapsed if elapsed else None,
               "ttft_median_s":statistics.median(ttft) if ttft else None,
               "ttft_p90_s":float(pd.Series(ttft).quantile(.9)) if ttft else None,
               "tpot_median_s":statistics.median(tpot) if tpot else None,
               "goodput_requests_per_s":good/elapsed if elapsed else None,
               "goodput_count":good,"server_metrics_before":before,"server_metrics_after":after}
        dump(level,d/f"load_level_{c}.json")
        all_records.extend(recs)
        mlflow.log_metrics({k:v for k,v in level.items() if isinstance(v,(int,float)) and v is not None},step=c)
    await client.close()
    return all_records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--experiment",choices=["exp1","exp1_cache","exp2","exp3"],required=True)
    p.add_argument("--config",default="configs/experiment.yaml")
    p.add_argument("--repeats",type=int,default=None)
    a=p.parse_args()
    cfg=load_cfg(a.config); endpoint=read_endpoint(cfg["endpoint"])
    factory=PromptFactory(cfg["tokenizer"])
    rid,d,meta=new_run(a.experiment)
    (d/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    mlflow_setup()
    try:
        with mlflow.start_run(run_name=rid):
            mlflow.log_params({"experiment":a.experiment,"model":cfg["model"],"temperature":0.0,
                               "seed":cfg["seed"],"endpoint":endpoint["base_url"]})
            client=sync_client(endpoint); warmup(client,cfg); client.close()
            if a.experiment=="exp3":
                records=asyncio.run(run_load(cfg,endpoint,factory,d))
            else:
                default=cfg.get(a.experiment,{}).get("repeats",5)
                records=run_seq(a.experiment,cfg,endpoint,factory,d,a.repeats or default)
            mlflow.log_artifacts(str(d),artifact_path="run")
            finish(meta,d,"completed")
            mlflow.log_metric("records",len(records))
        print(d)
    except Exception:
        finish(meta,d,"failed")
        raise

if __name__=="__main__": main()
