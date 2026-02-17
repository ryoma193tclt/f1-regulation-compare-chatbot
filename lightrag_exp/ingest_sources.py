import os
import re
import hashlib
import asyncio
import logging
from pathlib import Path

import requests
import trafilatura

from lightrag import LightRAG
from lightrag.utils import setup_logger
from lightrag.llm.openai import openai_embed, gpt_4o_mini_complete
from lightrag.kg.shared_storage import initialize_pipeline_status

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ====== ログ設定 ======
setup_logger("lightrag", level="INFO")
logging.getLogger("lightrag").setLevel(logging.ERROR)

# ====== パス設定 ======
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

WORKING_DIR = str(BASE_DIR / "rag_storage")

# ingest済みフラグ
INGEST_FLAG = Path(WORKING_DIR) / ".INGEST_DONE"

# ====== 入力ソース（PDF3 + Web5） ======
PDF_SOURCES = [
    {
        "year": 2025,
        "doc_type": "regulation",
        "path": DATA_DIR / "fia_2025_formula_1_technical_regulations.pdf",
        "title": "FIA 2025 F1 Technical Regulations",
    },
    {
        "year": 2026,
        "doc_type": "regulation",
        "path": DATA_DIR / "fia_2026_formula_1_technical_regulations.pdf",
        "title": "FIA 2026 F1 Technical Regulations",
    },

    {
        "year": 2026,
        "doc_type": "analysis",
        "path": DATA_DIR / "medium_2026_overview.pdf",
        "title": "Medium: 2026 regs overview (PDF saved)",
    },
]

WEB_SOURCES = [
    {
        "year": 2026,
        "doc_type": "official_summary",
        "url": "https://www.formula1.com/en/latest/article/fia-unveils-formula-1-regulations-for-2026-and-beyond-featuring-more-agile.75qJiYOHXgeJqsVQtDr2UB",
        "title": "F1.com: FIA unveils 2026 regulations",
    },
    {
        "year": 2026,
        "doc_type": "official_summary",
        "url": "https://www.formula1.com/en/latest/article/explained-2026-aerodynamic-regulations-fia-x-mode-z-mode-.26c1CtOzCmN3GfLMywrgb2",
        "title": "F1.com: Explained 2026 aero (X/Z modes)",
    },
    {
        "year": 2026,
        "doc_type": "analysis",
        "url": "https://destinationformula1.com/news/how-the-new-f1-2026-regulations-will-transform-overtaking/",
        "title": "DestinationF1: 2026 regs & overtaking",
    },
    {
        "year": 2026,
        "doc_type": "analysis",
        "url": "https://arstechnica.com/cars/2025/12/formula-1-is-deploying-new-jargon-for-2026/",
        "title": "ArsTechnica: 2026 aero jargon",
    },
    {
        "year": 2025,
        "doc_type": "wiki",
        "url": "https://en.wikipedia.org/wiki/2025_Formula_One_World_Championship",
        "title": "Wikipedia: 2025 F1 season",
    },
]

# ====== ユーティリティ ======
def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def _safe_slug(s: str, max_len: int = 80) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s[:max_len] if len(s) > max_len else s

def fetch_main_text(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
        "Referer": "https://www.google.com/",
    }
    r = requests.get(url, timeout=30, headers=headers)
    r.raise_for_status()

    text = trafilatura.extract(
        r.text,
        include_comments=False,
        include_tables=False,
        favor_recall=True,
    )
    if not text or len(text.strip()) < 400:
        raise RuntimeError(f"Extraction failed or too short: {url}")
    return text.strip()

async def ingest_all(rag: LightRAG, *, track_id: str):
    docs: list[Document] = []

    # --- PDFs ---
    for src in PDF_SOURCES:
        path: Path = src["path"]
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        year = src["year"]
        doc_type = src["doc_type"]
        title = src["title"]

        pages = PyPDFLoader(str(path)).load()
        for p in pages:
            page_no = p.metadata.get("page")
            content = (
                f"[YEAR={year}]\n"
                f"[DOC_TYPE={doc_type}]\n"
                f"[TITLE={title}]\n"
                f"[SOURCE_PATH={path}]\n\n"
                f"{p.page_content}"
            )
            docs.append(Document(
                page_content=content,
                metadata={
                    "year": year,
                    "doc_type": doc_type,
                    "title": title,
                    "source": str(path),
                    "page": page_no,
                },
            ))

    # --- Web ---
    for src in WEB_SOURCES:
        year = src["year"]
        doc_type = src["doc_type"]
        url = src["url"]
        title = src["title"]

        try:
            text = fetch_main_text(url)
        except Exception as e:
            print(f"[WARN] Skip web source: {url}\n  -> {type(e).__name__}: {e}")
            continue

        content = (
            f"[YEAR={year}]\n"
            f"[DOC_TYPE={doc_type}]\n"
            f"[TITLE={title}]\n"
            f"[SOURCE_URL={url}]\n\n"
            f"{text}"
        )
        docs.append(Document(
            page_content=content,
            metadata={
                "year": year,
                "doc_type": doc_type,
                "title": title,
                "source_url": url,
            },
        ))

    # --- Split ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        add_start_index=True,
    )
    splits = splitter.split_documents(docs)

    # --- Payload ---
    inputs, ids, file_paths = [], [], []
    for d in splits:
        md = d.metadata
        year = md.get("year", "NA")
        doc_type = md.get("doc_type", "NA")
        page = md.get("page")
        title = md.get("title", "NA")

        inputs.append(d.page_content)

        content_hash = _sha1(d.page_content)[:12]
        page_str = f"{int(page):04d}" if isinstance(page, int) else "NA"
        title_slug = _safe_slug(title)

        ids.append(f"f1:{year}:{doc_type}:{title_slug}:p{page_str}:{content_hash}")
        file_paths.append(md.get("source") or md.get("source_url") or "NA")

    await rag.ainsert(inputs, ids=ids, file_paths=file_paths, track_id=track_id)
    return {"num_docs": len(docs), "num_chunks": len(splits)}

async def main():
    print("script      =", Path(__file__).resolve())
    print("WORKING_DIR =", WORKING_DIR)
    print("DATA_DIR    =", DATA_DIR)

    os.makedirs(WORKING_DIR, exist_ok=True)

    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
    )

    try:
        await rag.initialize_storages()
        await initialize_pipeline_status()

        if INGEST_FLAG.exists():
            print("Skip ingest: already done.")
        else:
            stats = await ingest_all(rag, track_id="fia-2025-2026-8sources")
            print("Ingest stats:", stats)
            INGEST_FLAG.write_text("ok", encoding="utf-8")

    finally:
        await rag.finalize_storages()

if __name__ == "__main__":
    asyncio.run(main())
