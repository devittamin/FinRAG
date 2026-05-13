from fastapi import APIRouter, Header, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
from backend.config import (
    get_global, get_hybrid, get_dense, get_judge,
    update_settings_dict,
)

router = APIRouter()


def _verify_api_key(x_api_key: str = Header(default="")):
    cfg = get_global()
    if cfg.env == "production" and x_api_key != cfg.api_secret_key:
        raise HTTPException(status_code=403, detail="Invalid API key")


class ConfigPayload(BaseModel):
    """설정 패널에서 보내는 전체 설정값. 모두 Optional로 부분 업데이트 가능."""
    # 전역
    pipeline_type: Optional[str] = None
    es_host: Optional[str] = None
    # hybrid
    hybrid_embed_url: Optional[str] = None
    hybrid_embed_model: Optional[str] = None
    hybrid_embed_dims: Optional[int] = None
    hybrid_embed_api_key: Optional[str] = None
    hybrid_es_index: Optional[str] = None
    hybrid_generator_url: Optional[str] = None
    hybrid_generator_model: Optional[str] = None
    hybrid_generator_api_key: Optional[str] = None
    hybrid_bm25_weight: Optional[float] = None
    hybrid_vector_weight: Optional[float] = None
    hybrid_top_k: Optional[int] = None
    # dense
    dense_embed_url: Optional[str] = None
    dense_embed_model: Optional[str] = None
    dense_embed_dims: Optional[int] = None
    dense_embed_api_key: Optional[str] = None
    dense_embed_device: Optional[str] = None
    dense_es_index: Optional[str] = None
    dense_generator_url: Optional[str] = None
    dense_generator_model: Optional[str] = None
    dense_generator_api_key: Optional[str] = None
    dense_top_k: Optional[int] = None
    # judge
    judge_use: Optional[bool] = None
    judge_url: Optional[str] = None
    judge_model: Optional[str] = None
    judge_api_key: Optional[str] = None


@router.get("/config")
async def get_config(_: None = Depends(_verify_api_key)):
    """현재 전체 설정값 반환 (API Key는 마스킹)"""
    g = get_global()
    h = get_hybrid()
    d = get_dense()
    j = get_judge()

    def mask(v: str) -> str:
        if not v:
            return ""
        return v[:4] + "****" if len(v) > 4 else "****"

    return {
        "pipeline_type": g.pipeline_type,
        "es_host": g.es_host,
        "hybrid": {
            "embed_url": h.embed_url,
            "embed_model": h.embed_model,
            "embed_dims": h.embed_dims,
            "embed_api_key": mask(h.embed_api_key),
            "es_index": h.es_index,
            "generator_url": h.generator_url,
            "generator_model": h.generator_model,
            "generator_api_key": mask(h.generator_api_key),
            "bm25_weight": h.bm25_weight,
            "vector_weight": h.vector_weight,
            "top_k": h.top_k,
        },
        "dense": {
            "embed_url": d.embed_url,
            "embed_model": d.embed_model,
            "embed_dims": d.embed_dims,
            "embed_api_key": mask(d.embed_api_key),
            "embed_device": d.embed_device,
            "es_index": d.es_index,
            "generator_url": d.generator_url,
            "generator_model": d.generator_model,
            "generator_api_key": mask(d.generator_api_key),
            "top_k": d.top_k,
        },
        "judge": {
            "use_judge": j.use,
            "judge_url": j.url,
            "judge_model": j.model,
            "judge_api_key": mask(j.api_key),
        },
    }


@router.post("/config")
async def update_config(
    payload: ConfigPayload,
    _: None = Depends(_verify_api_key),
):
    """설정 패널에서 변경 요청 처리. None이 아닌 값만 업데이트."""
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    update_settings_dict(data)

    # 싱글턴 파이프라인 재초기화
    from backend.core.pipeline.factory import PipelineManager
    PipelineManager.get().reinitialize()

    return {"status": "ok", "updated": list(data.keys())}


@router.get("/health")
async def health():
    """서비스 상태 확인"""
    g = get_global()
    return {
        "status": "ok",
        "pipeline_type": g.pipeline_type,
        "env": g.env,
    }