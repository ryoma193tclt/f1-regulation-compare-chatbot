"""from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..services.graph_rag_compare_2025_2026 import compare_lightrag

compare_router_lightrag = APIRouter()

class CompareRequest(BaseModel):
    text: str
    user_full_name: str | None = None
    session_id: str | None = None

@compare_router_lightrag.post("/compare_lightrag/")
async def compare_rag_system_lightrag(req: CompareRequest):
    try:
        answer = await compare_lightrag(req.text)
        return {
            "output": answer,
            "intermediate_actions": [],  # 今は空でOK
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..langgraph.workflow import get_compare_app

compare_router_lightrag = APIRouter()

class CompareRequest(BaseModel):
    text: str
    user_full_name: str | None = None
    session_id: str | None = None

@compare_router_lightrag.post("/compare_lightrag/")
async def compare_rag_system_lightrag(req: CompareRequest):
    try:
        app = get_compare_app()

        result = await app.ainvoke({"query": req.text, "answer": ""})

        return {
            "output": result["answer"],
            "intermediate_actions": result.get("trace", []),
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))