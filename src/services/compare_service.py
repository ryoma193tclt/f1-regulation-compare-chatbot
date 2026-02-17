from __future__ import annotations

import os
import asyncio
from pathlib import Path
from typing import Optional

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_embed, gpt_4o_mini_complete
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import setup_logger

# --------------------
# Basic setup
# --------------------
setup_logger("lightrag", level="INFO")

BASE_DIR = Path(__file__).resolve().parents[2]

# ★ 2025 / 2026 専用のRAGストレージ（あなたの環境に合わせて）
WORKING_DIR = str(BASE_DIR / "rag_storage")

# singleton（FastAPIプロセス内で共有）
_rag: Optional[LightRAG] = None
_lock = asyncio.Lock()


print("LightRAG WORKING_DIR =", WORKING_DIR)
print("WORKING_DIR exists?  =", Path(WORKING_DIR).exists())
print("WORKING_DIR contents =", list(Path(WORKING_DIR).glob("*"))[:10])



# --------------------
# Utility
# --------------------
def _soft_trim(text: str, max_chars: int = 1500) -> str:
    """
    Soft length control:
    - If text is not too long, return as is
    - If clearly too long, cut roughly and add "..."
    """
    if not text:
        return text

    t = " ".join(text.split())  # simple whitespace normalization
    if len(t) <= max_chars:
        return t

    return t[: max_chars - 3].rstrip() + "..."


def _build_prompt(query: str) -> str:
    """
    English instruction prompt with STRICT rules.
    """
    return f"""
You are an assistant comparing Formula 1 technical regulations.

MANDATORY RULES:
1. Use ONLY the information contained in the provided reference documents. Do NOT add assumptions, general knowledge, or external facts.
2. The answer MUST be written in English and should be kept within ~1000 characters.
3. Start with a clear conclusion in one sentence, followed by a short explanation.
4. Avoid overly complex technical terms. Assume the reader has intermediate-level knowledge. If a technical term is necessary, keep it simple.

If the documents do not contain relevant information, respond exactly like this:
Conclusion: Not found in the provided documents.
Explanation: The retrieved references did not mention it clearly.

TASK:
Compare the 2025 and 2026 Formula 1 technical regulations regarding the following topic:

"{query}"

OUTPUT FORMAT (strict):
Conclusion: ...
Explanation: ...
""".strip()


# --------------------
# RAG lifecycle
# --------------------
async def _get_rag() -> LightRAG:
    """
    Lazy initialization of LightRAG.
    This allows the router to call compare_lightrag() directly.
    """
    global _rag

    if _rag is not None:
        return _rag

    os.makedirs(WORKING_DIR, exist_ok=True)

    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
    )

    await rag.initialize_storages()
    await initialize_pipeline_status()

    _rag = rag
    return _rag


# --------------------
# Public API (called from router)
# --------------------
async def compare_lightrag(query: str) -> str:
    """
    Called from FastAPI router.

    Example:
        /compare_lightrag/?query=underfloor downforce
    """
    rag = await _get_rag()
    prompt = _build_prompt(query)

    async with _lock:
        raw_answer = await rag.aquery(
            prompt,
            param=QueryParam(mode="hybrid"),
        )

    # Soft trimming (safety net)
    return _soft_trim(str(raw_answer), max_chars=1050)
