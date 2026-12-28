"""Minimal Groq & Google Gemini REST client using httpx (no heavy ML dependencies)."""
from __future__ import annotations

import os
from pathlib import Path
import httpx

def _load_local_env() -> None:
    """Load key=value pairs from repo-root .env without overwriting existing env vars."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_local_env()

DEFAULT_MODELS = {
    "Groq": "llama-3.3-70b-versatile",
    "Gemini": "gemini-2.0-flash",
}

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def get_default_provider() -> str:
    env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if env_provider == "gemini":
        return "Gemini"
    if env_provider == "groq":
        return "Groq"
    if os.getenv("GROQ_API_KEY"):
        return "Groq"
    if os.getenv("GEMINI_API_KEY"):
        return "Gemini"
    return "Groq"


def get_api_key(provider: str, user_key: str = "") -> str:
    cleaned = (user_key or "").strip()
    if cleaned:
        return cleaned
    if provider == "Groq":
        return os.getenv("GROQ_API_KEY", "").strip()
    if provider == "Gemini":
        return os.getenv("GEMINI_API_KEY", "").strip()
    return ""


def get_model(provider: str, custom_model: str = "") -> str:
    cleaned = (custom_model or "").strip()
    if cleaned:
        return cleaned
    if provider == "Groq":
        return os.getenv("GROQ_MODEL", DEFAULT_MODELS["Groq"]).strip()
    return os.getenv("GEMINI_MODEL", DEFAULT_MODELS["Gemini"]).strip()


def build_groq_payload(
    messages: list[dict[str, str]],
    model: str,
    system_prompt: str,
    temperature: float,
) -> dict:
    full_messages = []
    if system_prompt.strip():
        full_messages.append({"role": "system", "content": system_prompt.strip()})
    for m in messages:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            full_messages.append({"role": m["role"], "content": str(m["content"])})
    return {
        "model": model,
        "messages": full_messages,
        "temperature": float(temperature),
        "max_tokens": int(os.getenv("MAX_TOKENS", "1024")),
    }


def build_gemini_payload(
    messages: list[dict[str, str]],
    system_prompt: str,
    temperature: float,
) -> dict:
    contents = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and content:
            contents.append(
                {
                    "role": "user" if role == "user" else "model",
                    "parts": [{"text": str(content)}],
                }
            )
    payload: dict = {
        "contents": contents,
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(os.getenv("MAX_TOKENS", "1024")),
        },
    }
    if system_prompt.strip():
        payload["system_instruction"] = {"parts": [{"text": system_prompt.strip()}]}
    return payload


def chat_completion(
    messages: list[dict[str, str]],
    provider: str = "Groq",
    api_key: str = "",
    model: str = "",
    system_prompt: str = "You are a helpful, concise, accurate AI assistant.",
    temperature: float = 0.7,
    timeout: float = 30.0,
) -> str:
    """Send a multi-turn chat request to Groq or Google Gemini and return the assistant text."""
    resolved_key = get_api_key(provider, api_key)
    if not resolved_key:
        env_var = "GROQ_API_KEY" if provider == "Groq" else "GEMINI_API_KEY"
        hint = "console.groq.com/keys" if provider == "Groq" else "aistudio.google.com/apikey"
        raise ValueError(
            f"Missing {provider} API key. Set {env_var} or paste your free key in API Settings ({hint})."
        )

    resolved_model = get_model(provider, model)

    if provider == "Groq":
        payload = build_groq_payload(messages, resolved_model, system_prompt, temperature)
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {resolved_key}"},
                json=payload,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Groq API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    if provider == "Gemini":
        payload = build_gemini_payload(messages, system_prompt, temperature)
        url = GEMINI_URL_TEMPLATE.format(model=resolved_model)
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                url,
                headers={"x-goog-api-key": resolved_key},
                json=payload,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no response candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    raise ValueError(f"Unsupported provider: {provider}")
