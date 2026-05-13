from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers.chat import router as chat_router
from backend.routers.config_router import router as config_router
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(
    title="RAG Testbed API",
    description="금융 약관 RAG 테스트베드 - 모듈형 파이프라인",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, tags=["Chat"])
app.include_router(config_router, tags=["Config"])


@app.on_event("startup")
async def startup():
    from backend.config import get_global
    from backend.core.pipeline.factory import PipelineManager
    cfg = get_global()
    print(f"[RAG Testbed] 시작 - PIPELINE_TYPE={cfg.pipeline_type}, ENV={cfg.env}")
    PipelineManager.get()