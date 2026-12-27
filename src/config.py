"""Configuration, OpenAI-compatible client (DeepSeek / OpenAI), and JSON-mode helper."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# Copy the values in .env into environment variables so os.getenv can read them.
load_dotenv()

# "Some Pydantic model". Lets call_structured_llm return whichever type you ask for.
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Settings:
    """Holds the app's settings: API key, LLM address, model name and folders.

    frozen=True means the values cannot be changed after creation.
    """
    api_key: str
    base_url: str
    llm_model: str
    pdf_dir: Path    # folder of PDFs, one per book
    index_dir: Path  # folder of saved maps, one JSON file per book


def get_settings() -> Settings:
    """Build a Settings object from .env, using defaults for anything missing."""
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    llm_model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL", "deepseek-chat")
    return Settings(
        api_key=api_key,
        base_url=base_url,
        llm_model=llm_model,
        pdf_dir=Path(os.getenv("PDF_DIR", "data")),
        index_dir=Path(os.getenv("INDEX_DIR", "index")),
    )


def get_llm_client(settings: Settings | None = None) -> OpenAI:
    """Create the object that talks to the LLM.

    It uses the OpenAI library, but base_url sends requests to DeepSeek by default.
    """
    cfg = settings or get_settings()
    placeholders = {"", "your-deepseek-api-key-here", "your-openai-api-key-here"}
    if cfg.api_key.strip() in placeholders:
        raise RuntimeError(
            "API key is missing. Open .env and set DEEPSEEK_API_KEY (or OPENAI_API_KEY)."
        )
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)


def call_structured_llm(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    temperature: float = 0.0,
) -> T:
    """Ask the LLM a question and get back a Python object instead of loose text.

    1. Describe the wanted JSON shape (from response_model) in the prompt.
    2. Call the LLM in JSON mode.
    3. Check the reply against response_model. A wrong shape raises an error.
    """
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    full_system = (
        f"{system_prompt}\n\n"
        "You MUST respond with a single valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no extra commentary):\n"
        f"{schema_json}"
    )

    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    # Strip accidental markdown code fences if present
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()

    return response_model.model_validate_json(raw)
