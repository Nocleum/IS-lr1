from pathlib import Path
from transformers import AutoTokenizer

INSTRUCTION = "Summarize the following text in one sentence."

class PromptFactory:
    def __init__(self, tokenizer_name, text_path="data/pride_and_prejudice.txt"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.text = Path(text_path).read_text(encoding="utf-8", errors="replace")
        self.book_ids = self.tokenizer.encode(self.text, add_special_tokens=False)

    def messages(self, target_book_tokens, request_label, unique=True):
        label = f"[request_id={request_label}]\n" if unique else ""
        ids = self.book_ids[:target_book_tokens]
        excerpt = self.tokenizer.decode(ids, skip_special_tokens=True)
        content = f"{label}{INSTRUCTION}\n\n{excerpt}"
        return [{"role": "user", "content": content}]

    def cache_messages(self, target_book_tokens):
        return self.messages(target_book_tokens, "same-prefix-cache-test", unique=False)
