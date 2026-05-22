from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class GeminiTextResponse:
    content: str
    response_metadata: dict[str, Any]


def gemini_auth_mode() -> str:
    return (os.getenv("GEMINI_AUTH_MODE") or "api_key").strip().lower()


def is_vertex_adc_mode() -> bool:
    return gemini_auth_mode() in {"vertex", "vertex_adc", "adc"}


def _vertex_model_name(model_name: str) -> str:
    return (model_name or "gemini-2.5-flash").removeprefix("models/")


def _api_model_name(model_name: str) -> str:
    model = model_name or "models/gemini-2.5-flash"
    return model if model.startswith("models/") else f"models/{model}"


def _vertex_project() -> str:
    return (
        os.getenv("GEMINI_VERTEX_PROJECT")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCLOUD_PROJECT")
        or ""
    )


def _vertex_location() -> str:
    return os.getenv("GEMINI_VERTEX_LOCATION") or os.getenv("GOOGLE_CLOUD_LOCATION") or "us-central1"


def generate_text(
    prompt: str,
    *,
    system_instruction: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: int = 512,
    timeout: Optional[int] = None,
) -> GeminiTextResponse:
    model_name = model_name or os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

    if is_vertex_adc_mode():
        project = _vertex_project()
        if not project:
            raise RuntimeError(
                "GEMINI_AUTH_MODE=vertex_adc requires GEMINI_VERTEX_PROJECT "
                "or GOOGLE_CLOUD_PROJECT"
            )

        from google import genai
        from google.genai import types

        client = genai.Client(
            vertexai=True,
            project=project,
            location=_vertex_location(),
        )
        response = client.models.generate_content(
            model=_vertex_model_name(model_name),
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        return GeminiTextResponse(
            content=(getattr(response, "text", None) or "").strip(),
            response_metadata={"auth_mode": "vertex_adc", "finish_reason": None},
        )

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_AUTH_MODE=api_key requires GOOGLE_API_KEY or GEMINI_API_KEY")

    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=_api_model_name(model_name),
        system_instruction=system_instruction,
    )
    kwargs = {
        "generation_config": genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    }
    if timeout:
        kwargs["request_options"] = {"timeout": timeout}

    response = model.generate_content(prompt, **kwargs)
    finish_reason = None
    try:
        finish_reason = response.candidates[0].finish_reason.name
    except Exception:
        finish_reason = None

    return GeminiTextResponse(
        content=(getattr(response, "text", None) or "").strip(),
        response_metadata={"auth_mode": "api_key", "finish_reason": finish_reason},
    )


class GeminiPromptChain:
    def __init__(self, prompt_template: Any, model_name: str):
        self.prompt_template = prompt_template
        self.model_name = model_name

    def invoke(self, inputs: dict[str, Any]) -> GeminiTextResponse:
        prompt = self.prompt_template.format(**inputs)
        return generate_text(
            prompt,
            model_name=self.model_name,
            temperature=0.1,
            max_output_tokens=4096,
            timeout=30,
        )
