from __future__ import annotations
from typing import Protocol
import ollama

class Provider(Protocol):
    def explain(self, prompt: str) -> str: ...

class OllamaProvider:
    def __init__(self, model: str = "llama3"):
        self.model = model
    def explain(self, prompt: str) -> str:
        # Push the model to emit strict JSON only.
        system = (
            "You are a senior data engineer. Be concise and practical. "
            "Always respond with a SINGLE JSON object only, no markdown, no code fences."
        )
        resp = ollama.chat(model=self.model, messages=[
            {"role":"system","content":system},
            {"role":"user","content":prompt}
        ])
        return resp["message"]["content"]
