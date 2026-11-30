import json
import os
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class InsightProvider(Protocol):
    name: str

    def summarize(self, matched: list[str], missing: list[str], score: int) -> str: ...


class DemoProvider:
    name = "demo"

    def summarize(self, matched: list[str], missing: list[str], score: int) -> str:
        if not matched and not missing:
            return "Add more detail to your resume and job description to get a useful comparison."
        if score >= 75:
            opening = "Your profile aligns well with this role."
        elif score >= 45:
            opening = "You have a promising foundation for this role."
        else:
            opening = "This role has several areas to prepare for."
        if missing:
            return f"{opening} Prioritize {', '.join(missing[:3])} and connect them to practical projects."
        return f"{opening} Reinforce your experience with concrete project outcomes and examples."


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(self) -> None:
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is required when LLM_PROVIDER=openai.")

    def summarize(self, matched: list[str], missing: list[str], score: int) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.3,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Give concise, practical career coaching based only on the supplied "
                        "skill analysis. Do not invent experience or claim a guaranteed outcome."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"match_score": score, "matched_skills": matched, "skill_gaps": missing}
                    ),
                },
            ],
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=20) as response:
                body = json.loads(response.read())
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"LLM provider request failed: {error}") from error
        try:
            content = body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as error:
            raise RuntimeError("LLM provider returned an unexpected response.") from error
        if not content:
            raise RuntimeError("LLM provider returned an empty summary.")
        return content


def get_provider() -> InsightProvider:
    provider = os.getenv("LLM_PROVIDER", "demo").lower()
    if provider == "demo":
        return DemoProvider()
    if provider == "openai":
        return OpenAICompatibleProvider()
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")
