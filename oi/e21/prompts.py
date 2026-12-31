"""prompts.py — E21's two prompt constructions, one place for training-time parity checks.

Why this module (freeze-check N2): "only the base changes" needs X's stack inference to see the SAME
prompt string X saw in training. oi.train.sft builds it inline (sft.py main: apply_chat_template over one user turn of
fatura_prompt_v1, tokenize=False, add_generation_prompt=True, enable_thinking=False). stack_prompt repeats that call
exactly, with no system turn of our own, so a template's default system text stays in: OLMo 3's template injects "You
are a helpful function-calling AI assistant. ..." when no system turn is given, and Granite 4.2's injects an empty system
turn (seen by rendering both chat templates, E21). a test checks the call against
sft.py's source (AST) and, where the tokenizer is cached, the OLMo default text in the rendered string.
raw_prompt = the E16 raw runner's construction with the E19 frontier protocol (e19_frontier_prompt_v1 as the system turn,
e19_shots_v1 as user/assistant turns, then the doc); a supplied system turn replaces OLMo's default text.
shots_from_export: e19_shots_v1 picked from the TRAIN export rows (a host has the export, not the raw FATURA files), and
refused unless they are the three docs the E19 frontier arms used (prereg arms.raw-3shot).
"""

from __future__ import annotations

from types import SimpleNamespace

SHOT_IDS = (
    "Template20_Instance179",
    "Template15_Instance167",
    "Template36_Instance119",
)  # e19_shots_v1, in order


def stack_prompt(tok, text: str) -> str:
    """The training prompt of oi.train.sft for dataset fatura (the same call, argument for argument)."""
    from oi.train.prompt_fatura import build_user_message

    return tok.apply_chat_template(
        [{"role": "user", "content": build_user_message(text)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def raw_prompt(tok, text: str, shots: list) -> str:
    """Baselines' E19 3-shot protocol in X's own chat template (thinking off)."""
    from oi.prompts.e19_prompt import build_messages

    system, msgs = build_messages(text, shots)
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, *msgs],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # Granite's template defaults to thinking ON; OLMo and Gemma ignore or honour it
    )


def shots_from_export(train_rows: list[dict]) -> list:
    """e19_shots_v1 from train export rows; SystemExit unless the ids are the pinned three."""
    from oi.prompts.e19_prompt import select_shots

    shots = select_shots(
        [
            SimpleNamespace(
                doc_id=r["doc_id"], layout=r["layout"], text=r["text"], target=r["target"], split="train"
            )
            for r in train_rows
        ],
        3,
    )
    if tuple(s.doc_id for s in shots) != SHOT_IDS:
        raise SystemExit(f"shot selection {[s.doc_id for s in shots]} differs from e19_shots_v1 {SHOT_IDS}")
    return shots
