from fastapi import FastAPI
from src.routers.compare_router import compare_router_lightrag

app =FastAPI()
app.include_router(compare_router_lightrag)