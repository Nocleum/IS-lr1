from pathlib import Path
import json, uuid, yaml, mlflow
from datetime import datetime, timezone

def now(): return datetime.now(timezone.utc).isoformat()
def new_run(experiment):
    rid = f"{experiment}_{uuid.uuid4().hex[:10]}"
    d = Path("runs")/rid; d.mkdir(parents=True, exist_ok=False)
    (d/"results.jsonl").touch()
    meta = {"run_id":rid,"work":"LR1","experiment":experiment,"status":"running",
            "started_at":now(),"ended_at":None}
    dump(meta,d/"metadata.json")
    return rid,d,meta

def append_jsonl(path, record):
    with open(path,"a",encoding="utf-8") as f:
        f.write(json.dumps(record,ensure_ascii=False,default=str)+"\n")
        f.flush()

def dump(obj,path):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")

def finish(meta,d,status="completed"):
    meta["status"]=status; meta["ended_at"]=now()
    dump(meta,d/"metadata.json")

def mlflow_setup():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr1_llm_serving")
