from .base import BasePipeline, PipelineResult
from backend.core.retriever.bge_dense_retriever import BgeDenseRetriever
from backend.core.llm.openai_client import build_llm_client
from backend.core.judge.llm_judge import LLMJudge
from backend.config import get_dense, get_judge
from langsmith import Client
import os
from uuid import uuid4


RAG_SYSTEM = """You are a Korean financial assistant. You MUST respond in Korean only.
당신은 은행의 친절한 금융 상담원입니다.
제공된 [참고 정보]를 바탕으로 사용자의 질문에 정확하게 답변하세요.
만약 참고 정보에 답이 없다면 아는 대로 답변하되, 정보가 부족하다면 솔직하게 말씀해 주세요."""


def _build_prompt(query: str, contexts: list[str]) -> str:
    ctx_text = "\n\n".join(contexts)
    return f"""[참고 정보]
{ctx_text}

[질문]
{query}

질문에 대한 답변을 참고 정보에 근거하여 작성해 주세요."""


class DenseRagPipeline(BasePipeline):
    """
    Dense RAG 파이프라인 with LangSmith 트래킹.
    임베딩: BAAI/bge-m3 (FlagEmbedding 로컬, 1024차원)
    검색: cosine script_score
    ES 인덱스: DENSE_ES_INDEX
    Generator: GPT-4.1-mini (기본) or 설정값
    """

    def __init__(self):
        cfg = get_dense()
        self._retriever = BgeDenseRetriever()
        self._llm = build_llm_client(
            url=cfg.generator_url,
            model=cfg.generator_model,
            api_key=cfg.generator_api_key,
        )
        self._judge = LLMJudge() if get_judge().use else None
        
        # LangSmith 클라이언트
        if os.getenv("LANGCHAIN_TRACING_V2") == "true":
            print(f"[DEBUG] LangSmith 활성화 시도")
            print(f"[DEBUG] LANGCHAIN_PROJECT: {os.getenv('LANGCHAIN_PROJECT')}")
            print(f"[DEBUG] LANGCHAIN_API_KEY 길이: {len(os.getenv('LANGCHAIN_API_KEY', ''))}")
            self._langsmith = Client()
            print(f"[DEBUG] LangSmith Client 생성 완료")
        else:
            print(f"[DEBUG] LANGCHAIN_TRACING_V2: {os.getenv('LANGCHAIN_TRACING_V2')}")
            self._langsmith = None

    async def run(self, query: str, **kwargs) -> PipelineResult:
        run_id = None
        if self._langsmith:
            run_id = uuid4()
            try:
                self._langsmith.create_run(
                    name="dense_rag_pipeline",
                    run_type="chain",
                    inputs={"query": query},
                    project_name=os.getenv("LANGCHAIN_PROJECT", "default"),
                    id=run_id,
                )
            except Exception as e:
                print(f"[LangSmith] create_run 실패: {e}")
                run_id = None
        
        try:
            # 1. Retrieve (bge-m3 dense)
            chunks = await self._retriever.retrieve(query)
            contexts = [c.text for c in chunks]
            sources = [
                {
                    "source": c.source,
                    "page": c.page,
                    "section": c.section,
                    "score": round(c.score, 4),
                    "text_preview": c.text[:200],
                }
                for c in chunks
            ]

            # 2. Generate
            prompt = _build_prompt(query, contexts)
            answer = await self._llm.generate(prompt=prompt, system=RAG_SYSTEM)

            # 3. Judge (선택)
            judge_result = None
            if self._judge:
                judge_result = await self._judge.evaluate(
                    query=query,
                    answer=answer,
                    contexts=contexts,
                )

            # LangSmith 성공 기록
            if self._langsmith and run_id:
                try:
                    self._langsmith.update_run(
                        run_id=run_id,
                        outputs={
                            "answer": answer,
                            "sources": sources,
                            "judge": judge_result.__dict__ if judge_result else None,
                        },
                    )
                except Exception as e:
                    print(f"[LangSmith] update_run 실패: {e}")

            return PipelineResult(
                answer=answer,
                pipeline_type="dense_rag",
                sources=sources,
                judge=judge_result,
                retrieval_scores=[c.score for c in chunks],
            )
        except Exception as e:
            # LangSmith 에러 기록
            if self._langsmith and run_id:
                try:
                    self._langsmith.update_run(run_id=run_id, error=str(e))
                except:
                    pass
            
            return PipelineResult(
                answer="",
                pipeline_type="dense_rag",
                error=str(e),
            )