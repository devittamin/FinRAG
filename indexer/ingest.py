"""
사용법:
  python -m indexer.ingest --pipeline hybrid_rag         --pdf-dir ./data
  python -m indexer.ingest --pipeline dense_rag          --pdf-dir ./data
  python -m indexer.ingest --pipeline hybrid_rerank      --pdf-dir ./data
"""
import argparse
import asyncio
import os
import re
import sys

import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── 공통 유틸 ─────────────────────────────────────────────────────────

def clean_pdf_text(t: str) -> str:
    t = t.replace("\u00ad", "")       # soft hyphen
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def infer_doc_type(file_name: str) -> str:
    if "특약" in file_name:    return "특약"
    if "상품설명서" in file_name: return "상품설명서"
    if "약관" in file_name:    return "약관"
    return "기타"


def extract_sections(text: str) -> list[str]:
    ms = re.findall(r"(?m)^(제\s*\d+\s*조)", text)
    out = []
    for x in ms:
        x = x.replace(" ", "")
        if x not in out:
            out.append(x)
    return out


def load_pdf_docs(pdf_dir: str) -> list[Document]:
    page_docs = []
    for file_name in os.listdir(pdf_dir):
        if not file_name.endswith(".pdf"):
            continue
        print(f"  Loading: {file_name}")
        doc = fitz.open(os.path.join(pdf_dir, file_name))
        for page_idx in range(len(doc)):
            text = clean_pdf_text(doc[page_idx].get_text())
            if not text:
                continue
            page_docs.append(Document(
                page_content=text,
                metadata={"source": file_name, "page": page_idx + 1},
            ))
        doc.close()
    print(f"  총 {len(page_docs)} 페이지 로드 완료")
    return page_docs


def chunk_documents(page_docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        length_function=len,
        separators=["\n제", "\n①", "\n②", "\n③", "\n④", "\n⑤", "\n\n", "\n", " ", ""],
    )
    chunk_docs = splitter.split_documents(page_docs)

    for i, d in enumerate(chunk_docs):
        secs = extract_sections(d.page_content)
        d.metadata["chunk_id"] = i
        d.metadata["doc_id"]   = d.metadata.get("source")
        d.metadata["doc_type"] = infer_doc_type(d.metadata.get("source", ""))
        d.metadata["sections"] = secs
        d.metadata["section"]  = secs[-1] if secs else None

    print(f"  총 {len(chunk_docs)} 청크 생성 완료")
    return chunk_docs


# ── Hybrid RAG 인덱서 (nomic-embed-text) ─────────────────────────────

def ingest_hybrid(pdf_dir: str):
    from backend.config import get_hybrid, get_global
    import httpx

    cfg = get_hybrid()
    g   = get_global()

    print(f"\n[hybrid_rag] 인덱스: {cfg.es_index}, 임베딩: {cfg.embed_model} ({cfg.embed_dims}차원)")

    page_docs   = load_pdf_docs(pdf_dir)
    chunk_docs  = chunk_documents(page_docs)
    chunk_texts = [d.page_content for d in chunk_docs]

    # 임베딩 (Ollama API)
    print("  임베딩 생성 중...")
    embeddings = []
    for i, text in enumerate(chunk_texts):
        r = httpx.post(
            f"{cfg.embed_url}/api/embeddings",
            json={"model": cfg.embed_model, "prompt": text},
            timeout=60,
        )
        r.raise_for_status()
        embeddings.append(r.json()["embedding"])
        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(chunk_texts)} 완료")

    print(f"  임베딩 완료: {len(embeddings)}개, 차원={len(embeddings[0])}")

    # ES 인덱스 생성
    es = Elasticsearch(g.es_host)
    if es.indices.exists(index=cfg.es_index):
        es.indices.delete(index=cfg.es_index)
        print(f"  기존 인덱스 삭제: {cfg.es_index}")

    mapping = {
        "settings": {
            "analysis": {
                "analyzer": {
                    "nori_analyzer": {
                        "type": "custom",
                        "tokenizer": "nori_tokenizer",
                        "filter": ["nori_part_of_speech"],
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "text":      {"type": "text", "analyzer": "nori_analyzer"},
                "embedding": {"type": "dense_vector", "dims": cfg.embed_dims, "index": True, "similarity": "cosine"},
                "source":    {"type": "keyword"},
                "page":      {"type": "integer"},
                "chunk_id":  {"type": "integer"},
                "doc_id":    {"type": "keyword"},
                "doc_type":  {"type": "keyword"},
                "section":   {"type": "keyword"},
                "sections":  {"type": "keyword"},
            }
        },
    }
    es.indices.create(index=cfg.es_index, body=mapping)
    print(f"  인덱스 생성: {cfg.es_index}")

    # 벌크 적재
    actions = []
    for i, d in enumerate(chunk_docs):
        actions.append({
            "_index": cfg.es_index,
            "_id": str(i),
            "_source": {
                "text":      chunk_texts[i],
                "embedding": embeddings[i],
                "source":    d.metadata.get("source"),
                "page":      d.metadata.get("page"),
                "chunk_id":  d.metadata.get("chunk_id"),
                "doc_id":    d.metadata.get("doc_id"),
                "doc_type":  d.metadata.get("doc_type"),
                "section":   d.metadata.get("section"),
                "sections":  d.metadata.get("sections", []),
            },
        })

    success, errors = bulk(es, actions, request_timeout=120)
    print(f"  적재 완료: {success}건, 오류: {len(errors) if errors else 0}건")
    es.close()


# ── Dense RAG 인덱서 (bge-m3) ─────────────────────────────────────────

def ingest_dense(pdf_dir: str):
    from backend.config import get_dense, get_global

    cfg = get_dense()
    g   = get_global()

    print(f"\n[dense_rag] 인덱스: {cfg.es_index}, 임베딩: {cfg.embed_model} ({cfg.embed_dims}차원)")

    page_docs   = load_pdf_docs(pdf_dir)
    chunk_docs  = chunk_documents(page_docs)
    chunk_texts = [d.page_content for d in chunk_docs]

    # 임베딩 (FlagEmbedding 로컬)
    print("  bge-m3 모델 로딩 중...")
    from FlagEmbedding import BGEM3FlagModel
    use_fp16 = cfg.embed_device in ("mps", "cuda")
    bge = BGEM3FlagModel(cfg.embed_model, use_fp16=use_fp16, device=cfg.embed_device)

    print("  임베딩 생성 중...")
    out = bge.encode(
        chunk_texts,
        batch_size=16,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    if isinstance(out, dict):
        vecs = out.get("dense_vecs")
        if vecs is None:
            vecs = out.get("dense_embeddings")
        if vecs is None:
            vecs = out.get("dense")
        if vecs is None:
            raise ValueError(f"Dense key not found. keys={list(out.keys())}")
    else:
        vecs = out
    embeddings = np.asarray(vecs, dtype=np.float32).tolist()
    print(f"  임베딩 완료: {len(embeddings)}개, 차원={len(embeddings[0])}")

    # ES 인덱스 생성
    es = Elasticsearch(g.es_host)
    if es.indices.exists(index=cfg.es_index):
        es.indices.delete(index=cfg.es_index)
        print(f"  기존 인덱스 삭제: {cfg.es_index}")

    mapping = {
        "mappings": {
            "properties": {
                "text":      {"type": "text"},
                "embedding": {"type": "dense_vector", "dims": cfg.embed_dims, "index": True, "similarity": "cosine"},
                "source":    {"type": "keyword"},
                "page":      {"type": "integer"},
                "chunk_id":  {"type": "integer"},
                "doc_id":    {"type": "keyword"},
                "doc_type":  {"type": "keyword"},
                "section":   {"type": "keyword"},
                "sections":  {"type": "keyword"},
            }
        }
    }
    es.indices.create(index=cfg.es_index, body=mapping)
    print(f"  인덱스 생성: {cfg.es_index}")

    # 벌크 적재
    actions = []
    for i, d in enumerate(chunk_docs):
        actions.append({
            "_index": cfg.es_index,
            "_id": str(i),
            "_source": {
                "text":      chunk_texts[i],
                "embedding": embeddings[i],
                "source":    d.metadata.get("source"),
                "page":      d.metadata.get("page"),
                "chunk_id":  d.metadata.get("chunk_id"),
                "doc_id":    d.metadata.get("doc_id"),
                "doc_type":  d.metadata.get("doc_type"),
                "section":   d.metadata.get("section"),
                "sections":  d.metadata.get("sections", []),
            },
        })

    success, errors = bulk(es, actions, request_timeout=120)
    print(f"  적재 완료: {success}건, 오류: {len(errors) if errors else 0}건")
    es.close()


# ── Hybrid Rerank 인덱서 (bge-m3 + Nori user_dict) ────────────────────

def ingest_hybrid_rerank(pdf_dir: str):
    from backend.config import get_hybrid_rerank, get_global

    cfg = get_hybrid_rerank()
    g   = get_global()

    print(f"\n[hybrid_rerank] 인덱스: {cfg.es_index}, 임베딩: {cfg.embed_model} ({cfg.embed_dims}차원)")

    page_docs   = load_pdf_docs(pdf_dir)
    chunk_docs  = chunk_documents(page_docs)
    chunk_texts = [d.page_content for d in chunk_docs]

    # 임베딩 (FlagEmbedding 로컬, dense_rag와 동일)
    print("  bge-m3 모델 로딩 중...")
    from FlagEmbedding import BGEM3FlagModel
    use_fp16 = cfg.embed_device in ("mps", "cuda")
    bge = BGEM3FlagModel(cfg.embed_model, use_fp16=use_fp16, device=cfg.embed_device)

    print("  임베딩 생성 중...")
    out = bge.encode(
        chunk_texts,
        batch_size=16,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    if isinstance(out, dict):
        vecs = out.get("dense_vecs")
        if vecs is None:
            vecs = out.get("dense_embeddings")
        if vecs is None:
            vecs = out.get("dense")
        if vecs is None:
            raise ValueError(f"Dense key not found. keys={list(out.keys())}")
    else:
        vecs = out
    embeddings = np.asarray(vecs, dtype=np.float32).tolist()
    print(f"  임베딩 완료: {len(embeddings)}개, 차원={len(embeddings[0])}")

    # ES 인덱스 생성 (Nori user_dict + POS filter — ipynb 동일 설정)
    es = Elasticsearch(g.es_host)
    if es.indices.exists(index=cfg.es_index):
        es.indices.delete(index=cfg.es_index)
        print(f"  기존 인덱스 삭제: {cfg.es_index}")

    mapping = {
        "settings": {
            "analysis": {
                "tokenizer": {
                    "nori_user_dict_tokenizer": {
                        "type": "nori_tokenizer",
                        "decompound_mode": "mixed",
                        "user_dictionary": "userdict_ko.txt",
                        "lenient": True,
                    }
                },
                "filter": {
                    "nori_pos_filter_min": {
                        "type": "nori_part_of_speech",
                        "stoptags": ["J", "E", "IC", "SP", "SF", "SE", "SSC", "SSO", "SC", "SY"],
                    }
                },
                "analyzer": {
                    "korean_analyzer": {
                        "type": "custom",
                        "tokenizer": "nori_user_dict_tokenizer",
                        "filter": ["lowercase", "nori_readingform", "nori_pos_filter_min"],
                    }
                },
            }
        },
        "mappings": {
            "properties": {
                "text":      {"type": "text", "analyzer": "korean_analyzer", "search_analyzer": "korean_analyzer"},
                "embedding": {"type": "dense_vector", "dims": cfg.embed_dims, "index": True, "similarity": "cosine"},
                "source":    {"type": "keyword"},
                "page":      {"type": "integer"},
                "chunk_id":  {"type": "integer"},
                "doc_id":    {"type": "keyword"},
                "doc_type":  {"type": "keyword"},
                "section":   {"type": "keyword"},
                "sections":  {"type": "keyword"},
            }
        },
    }
    es.indices.create(index=cfg.es_index, body=mapping)
    print(f"  인덱스 생성: {cfg.es_index}")

    # 벌크 적재
    actions = []
    for i, d in enumerate(chunk_docs):
        actions.append({
            "_index": cfg.es_index,
            "_id": str(i),
            "_source": {
                "text":      chunk_texts[i],
                "embedding": embeddings[i],
                "source":    d.metadata.get("source"),
                "page":      d.metadata.get("page"),
                "chunk_id":  d.metadata.get("chunk_id"),
                "doc_id":    d.metadata.get("doc_id"),
                "doc_type":  d.metadata.get("doc_type"),
                "section":   d.metadata.get("section"),
                "sections":  d.metadata.get("sections", []),
            },
        })

    success, errors = bulk(es, actions, request_timeout=120)
    print(f"  적재 완료: {success}건, 오류: {len(errors) if errors else 0}건")
    es.close()


# ── 진입점 ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["hybrid_rag", "dense_rag", "hybrid_rerank"], required=True)
    parser.add_argument("--pdf-dir", default="./data", help="PDF 파일 디렉토리")
    args = parser.parse_args()

    if args.pipeline == "hybrid_rag":
        ingest_hybrid(args.pdf_dir)
    elif args.pipeline == "dense_rag":
        ingest_dense(args.pdf_dir)
    elif args.pipeline == "hybrid_rerank":
        ingest_hybrid_rerank(args.pdf_dir)

    print("\n인덱싱 완료!")