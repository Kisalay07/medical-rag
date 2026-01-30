import os
from typing import Any, Dict, List
import requests

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

class GroqClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not set")

        # ✅ Use a VALID Groq model
        self.model = os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": min(max_tokens, 512),  # ✅ safety cap
            "stream": False,
        }

        r = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            json=payload,
            headers=headers,
            timeout=60,
        )

        # Better error visibility
        if r.status_code != 200:
            raise RuntimeError(f"Groq API error {r.status_code}: {r.text}")

        j = r.json()

        if "choices" not in j or not j["choices"]:
            raise RuntimeError(f"Invalid Groq response: {j}")

        return j["choices"][0]["message"]["content"]
