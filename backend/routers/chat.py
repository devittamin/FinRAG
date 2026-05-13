from fastapi import APIRouter, Header, HTTPException, Depends
from pydantic import BaseModel
from backend.core.pipeline.factory import PipelineManager
from backend.config import get_global

router = APIRouter()


class ChatRequest(BaseModel):
    query: str


class SourceItem(BaseModel):
    source: str
    page: int
    section: str | None = None
    score: float
    text_preview: str


class JudgeResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    score: float
    reason: str


class ChatResponse(BaseModel):
    answer: str
    pipeline_type: str
    sources: list[SourceItem] = []
    judge: JudgeResponse | None = None
    error: str = ""


def _verify_api_key(x_api_key: str = Header(default="")):
    cfg = get_global()
    if cfg.env == "production" and x_api_key != cfg.api_secret_key:
        raise HTTPException(status_code=403, detail="Invalid API key")


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    _: None = Depends(_verify_api_key),
):
    pipeline = PipelineManager.get().get_pipeline()
    print(f"[DEBUG] pipeline 타입: {type(pipeline).__name__}")
    result   = await pipeline.run(req.query)

    judge_resp = None
    if result.judge:
        judge_resp = JudgeResponse(
            faithfulness=result.judge.faithfulness,
            answer_relevancy=result.judge.answer_relevancy,
            context_precision=result.judge.context_precision,
            score=result.judge.score,
            reason=result.judge.reason,
        )

    return ChatResponse(
        answer=result.answer,
        pipeline_type=result.pipeline_type,
        sources=[SourceItem(**s) for s in result.sources],
        judge=judge_resp,
        error=result.error,
    )