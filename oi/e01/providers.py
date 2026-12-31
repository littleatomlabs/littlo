"""providers.py — E01 frontier adapters (Bedrock Claude, Vertex Gemini) returning oi.infer.api.Completion.

Model IDs and list prices live in a models config with date + source URL (no number without a recorded source); nothing is
hard-coded here. Temperature 0 everywhere (reproducible greedy-ish decoding; frontier APIs are not bit-deterministic —
stated in the manifest). Few-shot shots are passed as real chat turns, identical to the local models' prompt.
"""

from __future__ import annotations

import os

from oi.infer.api import Completion


def bedrock_provider(
    model_id: str,
    system: str,
    shots_msgs: list[dict],
    max_tokens: int,
    profile: str,
    region: str,
    temperature: float | None = 0.0,
):
    """temperature=None omits the parameter (additive, E19 2026-12-11): Sonnet 5.x takes no temperature on the Claude
    API, so the Bedrock route sends none either and both routes use the model's default sampling. Default unchanged."""
    import boto3

    client = boto3.Session(profile_name=profile, region_name=region).client("bedrock-runtime")
    base = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in shots_msgs]

    def call(doc_text: str) -> Completion:
        r = client.converse(
            modelId=model_id,
            system=[{"text": system}],
            messages=base + [{"role": "user", "content": [{"text": doc_text}]}],
            inferenceConfig={
                "maxTokens": max_tokens,
                **({"temperature": temperature} if temperature is not None else {}),
            },
        )
        text = "".join(b.get("text", "") for b in r["output"]["message"]["content"])
        u = r["usage"]
        return Completion(text, u["inputTokens"], u["outputTokens"])

    return call


def anthropic_provider(model_id: str, system: str, shots_msgs: list[dict], max_tokens: int):
    """Claude API (api.anthropic.com), used ONLY for the Sonnet 5.5 arm (fallback route).

    The key is read from ANTHROPIC_API_KEY by the SDK; it is never printed, logged or stored. Same prompt turns as the
    Bedrock arm. NOTE: the Sonnet 5.x API takes no `temperature` (SDK 2.14 has no such parameter), so this arm uses
    the model's default sampling, unlike the temperature-0 arms; stated in the ledger notes.
    """
    import anthropic

    client = anthropic.Anthropic(max_retries=0)  # retries/backoff are handled by oi.infer.api.run_one
    base = [{"role": m["role"], "content": m["content"]} for m in shots_msgs]

    def call(doc_text: str) -> Completion:
        r = client.messages.create(
            model=model_id,
            system=system,
            messages=base + [{"role": "user", "content": doc_text}],
            max_tokens=max_tokens,
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return Completion(text, r.usage.input_tokens, r.usage.output_tokens)

    return call


def vertex_provider(
    model_id: str,
    system: str,
    shots_msgs: list[dict],
    max_tokens: int,
    json_mode: bool,
    thinking_level: str | None,
    location: str | None = None,
):
    from google import genai
    from google.genai import types
    from google.oauth2 import service_account

    # Service-account key for <gcp-project> ONLY (never gcloud's default account/project).
    creds = service_account.Credentials.from_service_account_file(
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"],
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    # Per-request timeout (additive, E11 2026-12-02): long DocILE calls with heavy thinking hung for > 15 min without one;
    # a timed-out call is retried by oi.infer.api.run_one. OI_VERTEX_TIMEOUT_S unset = no timeout (Phase 1 behaviour).
    t = os.environ.get("OI_VERTEX_TIMEOUT_S")
    client = genai.Client(
        vertexai=True,
        project=os.environ["OI_VERTEX_PROJECT"],
        location=location or os.environ.get("OI_VERTEX_LOCATION", "global"),
        credentials=creds,
        **({"http_options": types.HttpOptions(timeout=int(float(t) * 1000))} if t else {}),
    )
    base = [
        types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
        for m in shots_msgs
    ]
    cfg = dict(system_instruction=system, temperature=0.0, max_output_tokens=max_tokens)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    if thinking_level:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    def call(doc_text: str) -> Completion:
        r = client.models.generate_content(
            model=model_id,
            contents=base + [types.Content(role="user", parts=[types.Part(text=doc_text)])],
            config=types.GenerateContentConfig(**cfg),
        )
        u = r.usage_metadata
        # thinking tokens are billed as output tokens (Vertex pricing page: "Text output (response and reasoning)")
        out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        return Completion(r.text or "", u.prompt_token_count or 0, out)

    return call
