from pydantic_settings import BaseSettings, SettingsConfigDict
import os


class HybridRagSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="HYBRID_")
    
    embed_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    embed_dims: int = 768
    embed_api_key: str = ""
    es_index: str = "financial_terms"
    generator_url: str = "http://localhost:11434"
    generator_model: str = "qwen2.5:7b"
    generator_api_key: str = ""
    bm25_weight: float = 0.4
    vector_weight: float = 0.6
    top_k: int = 5


class DenseRagSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="DENSE_")
    
    embed_url: str = "local"
    embed_model: str = "BAAI/bge-m3"
    embed_dims: int = 1024
    embed_api_key: str = ""
    embed_device: str = "cpu"
    es_index: str = "woori_rag_dense_demo"
    generator_url: str = "https://api.openai.com/v1"
    generator_model: str = "gpt-4.1-mini"
    generator_api_key: str = ""
    top_k: int = 5


class HybridRerankSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="HYBRID_RERANK_")

    embed_model: str = "BAAI/bge-m3"
    embed_dims: int = 1024
    embed_device: str = "cpu"
    es_index: str = "woori_rag_hybrid_nori"
    generator_url: str = "https://api.openai.com/v1"
    generator_model: str = "gpt-4.1-mini"
    generator_api_key: str = ""
    topk_bm25: int = 20
    topk_dense: int = 20
    candidate_k: int = 20       # RRF 후 reranker에 넘길 후보 수
    top_n: int = 5              # reranker 최종 반환 수
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_text_maxlen: int = 800


class JudgeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="JUDGE_")
    
    use: bool = True
    url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    api_key: str = ""


class GlobalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    
    pipeline_type: str = "hybrid_rag"
    es_host: str = "http://localhost:9200"
    api_secret_key: str = "dev-secret-key"
    env: str = "development"


global_settings = GlobalSettings()
hybrid_settings = HybridRagSettings()
dense_settings = DenseRagSettings()
hybrid_rerank_settings = HybridRerankSettings()
judge_settings = JudgeSettings()


def get_global() -> GlobalSettings:
    return global_settings


def get_hybrid() -> HybridRagSettings:
    return hybrid_settings


def get_dense() -> DenseRagSettings:
    return dense_settings


def get_hybrid_rerank() -> HybridRerankSettings:
    return hybrid_rerank_settings


def get_judge() -> JudgeSettings:
    return judge_settings


def reload_settings():
    global global_settings, hybrid_settings, dense_settings, hybrid_rerank_settings, judge_settings
    global_settings = GlobalSettings()
    hybrid_settings = HybridRagSettings()
    dense_settings = DenseRagSettings()
    hybrid_rerank_settings = HybridRerankSettings()
    judge_settings = JudgeSettings()


def update_settings_dict(data: dict):
    env_map = {
        "pipeline_type":                        "PIPELINE_TYPE",
        "es_host":                              "ES_HOST",
        # hybrid_rag
        "hybrid_embed_url":                     "HYBRID_EMBED_URL",
        "hybrid_embed_model":                   "HYBRID_EMBED_MODEL",
        "hybrid_embed_dims":                    "HYBRID_EMBED_DIMS",
        "hybrid_embed_api_key":                 "HYBRID_EMBED_API_KEY",
        "hybrid_es_index":                      "HYBRID_ES_INDEX",
        "hybrid_generator_url":                 "HYBRID_GENERATOR_URL",
        "hybrid_generator_model":               "HYBRID_GENERATOR_MODEL",
        "hybrid_generator_api_key":             "HYBRID_GENERATOR_API_KEY",
        "hybrid_bm25_weight":                   "HYBRID_BM25_WEIGHT",
        "hybrid_vector_weight":                 "HYBRID_VECTOR_WEIGHT",
        "hybrid_top_k":                         "HYBRID_TOP_K",
        # dense_rag
        "dense_embed_url":                      "DENSE_EMBED_URL",
        "dense_embed_model":                    "DENSE_EMBED_MODEL",
        "dense_embed_dims":                     "DENSE_EMBED_DIMS",
        "dense_embed_api_key":                  "DENSE_EMBED_API_KEY",
        "dense_embed_device":                   "DENSE_EMBED_DEVICE",
        "dense_es_index":                       "DENSE_ES_INDEX",
        "dense_generator_url":                  "DENSE_GENERATOR_URL",
        "dense_generator_model":                "DENSE_GENERATOR_MODEL",
        "dense_generator_api_key":              "DENSE_GENERATOR_API_KEY",
        "dense_top_k":                          "DENSE_TOP_K",
        # hybrid_rerank
        "hybrid_rerank_embed_model":            "HYBRID_RERANK_EMBED_MODEL",
        "hybrid_rerank_embed_dims":             "HYBRID_RERANK_EMBED_DIMS",
        "hybrid_rerank_embed_device":           "HYBRID_RERANK_EMBED_DEVICE",
        "hybrid_rerank_es_index":               "HYBRID_RERANK_ES_INDEX",
        "hybrid_rerank_generator_url":          "HYBRID_RERANK_GENERATOR_URL",
        "hybrid_rerank_generator_model":        "HYBRID_RERANK_GENERATOR_MODEL",
        "hybrid_rerank_generator_api_key":      "HYBRID_RERANK_GENERATOR_API_KEY",
        "hybrid_rerank_topk_bm25":              "HYBRID_RERANK_TOPK_BM25",
        "hybrid_rerank_topk_dense":             "HYBRID_RERANK_TOPK_DENSE",
        "hybrid_rerank_candidate_k":            "HYBRID_RERANK_CANDIDATE_K",
        "hybrid_rerank_top_n":                  "HYBRID_RERANK_TOP_N",
        "hybrid_rerank_reranker_model":         "HYBRID_RERANK_RERANKER_MODEL",
        "hybrid_rerank_reranker_text_maxlen":   "HYBRID_RERANK_RERANKER_TEXT_MAXLEN",
        # judge
        "judge_use":                            "JUDGE_USE",
        "judge_url":                            "JUDGE_URL",
        "judge_model":                          "JUDGE_MODEL",
        "judge_api_key":                        "JUDGE_API_KEY",
    }
    for key, env_key in env_map.items():
        if key in data:
            os.environ[env_key] = str(data[key])
    reload_settings()