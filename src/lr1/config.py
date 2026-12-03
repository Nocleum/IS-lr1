from pathlib import Path
import yaml
def load_cfg(path="configs/experiment.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
