from pathlib import Path
import hashlib, json, requests
from transformers import AutoTokenizer

# URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
URL = "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/refs/heads/master/1342.txt"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"

def main():
    data = Path("data"); data.mkdir(exist_ok=True)
    path = data / "pride_and_prejudice.txt"
    if not path.exists():
        r = requests.get(URL, timeout=90); r.raise_for_status()
        path.write_bytes(r.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tok = AutoTokenizer.from_pretrained(MODEL)
    manifest = {
        "dataset": "Pride and Prejudice",
        "author": "Jane Austen",
        "source": "GITenberg/Pride-and-Prejudice_1342",
        "url": URL,
        "public_domain": True,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "tokenizer": MODEL,
        "tokenizer_vocab_size": len(tok),
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
if __name__ == "__main__": main()
