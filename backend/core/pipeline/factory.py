import threading
from .base import BasePipeline
from backend.config import get_global


class PipelineManager:
    """
    싱글턴 파이프라인 매니저.
    - 앱 시작 시 파이프라인 1개 생성
    - POST /config 이후 reinitialize() 호출 시 재생성
    - thread-safe (Lock 사용)
    """
    _instance: "PipelineManager | None" = None
    _lock = threading.Lock()

    def __init__(self):
        self._pipeline: BasePipeline | None = None
        self._pipeline_lock = threading.Lock()

    @classmethod
    def get(cls) -> "PipelineManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
                    cls._instance._build()
        return cls._instance

    def _build(self):
        """현재 설정값 기준으로 파이프라인 인스턴스 생성"""
        pipeline_type = get_global().pipeline_type

        if pipeline_type == "hybrid_rag":
            from .hybrid_rag_pipeline import HybridRagPipeline
            self._pipeline = HybridRagPipeline()

        elif pipeline_type == "dense_rag":
            from .dense_rag_pipeline import DenseRagPipeline
            self._pipeline = DenseRagPipeline()

        elif pipeline_type == "hybrid_rerank":
            from .hybrid_rerank_pipeline import HybridRerankPipeline
            self._pipeline = HybridRerankPipeline()

        elif pipeline_type == "plain":
            from .plain_pipeline import PlainPipeline
            self._pipeline = PlainPipeline()

        else:
            raise ValueError(
                f"알 수 없는 PIPELINE_TYPE: '{pipeline_type}'. "
                f"허용값: hybrid_rag, dense_rag, hybrid_rerank, plain"
            )

        print(f"[PipelineManager] 파이프라인 초기화 완료: {pipeline_type}")

    def reinitialize(self):
        """설정 변경 후 호출 — 파이프라인 재생성"""
        with self._pipeline_lock:
            self._build()

    def get_pipeline(self) -> BasePipeline:
        with self._pipeline_lock:
            if self._pipeline is None:
                self._build()
            return self._pipeline


def create_pipeline() -> BasePipeline:
    """기존 코드 호환용 — 싱글턴 매니저에서 반환"""
    return PipelineManager.get().get_pipeline()