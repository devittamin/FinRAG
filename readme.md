# FinRAG: 금융 상품 불완전 판매 방지를 위한 RAG 챗봇

금융 약관 문서 기반 RAG 파이프라인 챗봇. BM25 / Dense / Hybrid+Rerank 세 가지 검색 전략을 브라우저에서 실시간으로 전환하며 비교할 수 있습니다.

<p align="center">
  <img src="docs\images\main_image.png" width="80%" alt="Idempotency Diagram">
</p>

## 주제 및 배경 (Story)
* **기존의 한계:** 기존 은행 챗봇은 버튼 및 인텐트 기반 탐색 구조로 인해 원하는 정보를 얻기까지 과정이 복잡하며, 정확한 답변 대신 상품 페이지 링크만 연결해 주는 등 사용자 이탈이 발생했습니다.
* **해결 방안:** 금융 상품 문서 및 약관을 기반으로 정확한 대화형 답변과 **명확한 출처(Source)를 제공**하여 사용자 의도 파악부터 정보 확인까지의 단계를 축소하고, 할루시네이션으로 인한 불완전 판매 및 법적 리스크를 원천 차단하는 RAG 챗봇을 구축했습니다.

## 주요 역할 및 기여도 (My Role)
1. **청킹 전략 최적화:** 금융 문서의 맥락 소실 방지를 위해 청크마다 상품명을 태깅하는 **Prefix Strategy** 도입 및 실험을 통한 Chunk Size/Overlap 최적화.
2. **검색 엔진 튜닝 (Elasticsearch):** Sparse 검색(BM25) 파라미터 미세 조정 및 **Nori 형태소 분석기 Decompound Mode (discard/mixed/none) 비교 테스트**를 통한 최적의 인덱싱 설정 도출.
3. **하이브리드 아키텍처 및 평가 파이프라인 구축:** Dense/Sparse 검색 가중치 최적화 및 Reranker 도입. 주관적 평가를 배제하고 **LLM-as-a-Judge 프레임워크를 직접 구축**하여 정량적 데이터 기반의 최적 파이프라인(Hybrid + Rerank) 선정.

---

## 데이터 기반의 RAG 파이프라인 최적화 (실험 및 평가)

이 프로젝트는 직감에 의존하지 않고, **수십 차례의 A/B 테스트와 LLM 정량 평가**를 통해 최적의 금융 RAG 아키텍처를 도출해 낸 과정을 담고 있습니다.

### 1. 핵심 트러블슈팅 및 해결 전략

* **기존 검색의 한계:** 금융 문서 핵심인 숫자(금리) 및 고유명사 매칭 실패(Dense), 질의 의도 파악 불가(Sparse), 문서 분할(Chunking) 시 상품 맥락 소실 문제 직면.
* **해결 1 (맥락 유지):** **Prefix Strategy 도입**으로 모든 청크에 상품명을 태깅하여 분할된 문서의 문맥(Context) 유실 차단.
* **해결 2 (정확도 극대화):** Elasticsearch 기반 **Dense/Sparse 하이브리드 검색에 Reranker 결합**을 통해 키워드와 의미를 동시에 포착하는 검색 구조 완성.
* **데이터 기반 검증:** **LLM-as-a-Judge 평가 프레임워크 구축**으로 직감이 아닌 정량적 수치에 기반하여 최적의 파이프라인 조합 도출.

### 2. 상세 실험 결과 (Data Proof)

#### A. 청킹 및 Prefix 전략별 검색 성능 비교 (Recall@20 / MRR@10)
금융 데이터 특성에 맞춘 청킹 사이즈와 맥락 유지를 위한 3가지 Prefix 전략 조합 실험 결과입니다.

**[실험 변수: Prefix 전략 (맥락 주입 방식)]**
* **P0 (Base):** 메타데이터 없이 원본 문서의 텍스트만 사용
* **P1 (Doc Type):** **문서 유형(약관·특약 등)**을 청크 앞에 명시하여 형태 분류
* **P2 (Full Context):** **문서 유형 + 상품명 + 페이지**를 모두 포함하여 완벽한 출처와 문맥(Context) 제공
<p align="center">
  <img src="docs\images\perfix_image.png" width="80%" alt="Idempotency Diagram">
</p>

* **분석:** 짧은 청크 사이즈(300)와 상품명 Prefix 전략(P2)을 결합했을 때 가장 높은 MRR@10 점수(0.747)를 달성하여 맥락 유지 효과를 입증했습니다.

#### B. Nori 분석기 Decompound Mode 튜닝 (Elasticsearch)

Sparse 검색 품질 향상을 위해 한국어 형태소 분석기(Nori)의 복합어 분해(Decompound) 모드별 성능을 비교 및 최적화했습니다. 

금융 상품명(예: **'첫거래우대정기예금'**)을 기준으로 다음 3가지 토큰화 방식을 테스트했습니다.

- **`none` (분해 안 함)**: 원본 덩어리 하나로만 저장
  > 생성 토큰: `[첫거래우대정기예금]`
- **`mixed` (원본 + 분해)**: 원본과 분해된 토큰을 모두 저장
  > 생성 토큰: `[첫거래우대정기예금, 첫거래, 우대, 정기, 예금]`
- **`discard` (분해 후 원본 삭제)**: 원본을 삭제하고 분해된 토큰만 저장
  > 생성 토큰: `[첫거래, 우대, 정기, 예금]`

<p align="center">
  <img src="docs\images\nori_image.png" width="80%" alt="Idempotency Diagram">
</p>

* **분석:** **discard** 모드(복합어를 분해 후 원본 삭제)가 **mixed**나 **none** 대비 MRR@10 분포에서 유의미한 성능 향상을 보여 최적의 인덱싱 설정으로 채택했습니다.

#### C. 하이브리드 검색 가중치(Alpha) 최적화
Dense(벡터)와 Sparse(키워드) 검색 점수의 합산 비중을 조절하며 최적의 MRR 점수를 탐색했습니다.

<p align="center">
  <img src="docs\images\alpha_image.png" width="80%" alt="Idempotency Diagram">
</p>

* **분석:** **Dense Weight 0.7**일 때 MRR 0.7961로 최적의 성능을 보였으며, 전반적으로 Dense 기반 검색에 높은 가중치를 두되 Sparse 키워드 매칭을 적절히 혼합하는 것이 효율적임을 확인했습니다.

#### Rerank 후보 수(Top-N)에 따른 Trade-off 분석
지연 시간(Latency)과 정확도(Recall/MRR) 사이의 균형점을 찾기 위한 리랭킹 범위 설정 실험입니다.

| 리랭크 후보 수 (Top-N) | Recall@20 | MRR@10 | Latency (응답 속도) |
| :--- | :---: | :---: | :---: |
| Top-10 | 0.9935 | 0.7660 | **0.257 초** |
| **Top-15 (최적)** | **1.0000** | **0.7663** | **0.276 초** |
| Top-20 | 1.0000 | 0.7646 | 0.312 초 |
| Top-25 | 1.0000 | 0.7637 | 0.319 초 |
| Top-30 | 1.0000 | 0.7637 | 0.322 초 |
| Top-40 | 1.0000 | 0.7637 | 0.322 초 |
| Top-50 | 1.0000 | 0.7637 | 0.322 초 |
| Top-60 | 1.0000 | 0.7637 | 0.323 초 |

* **성과:** MRR 성능이 수렴하고 Latency가 수용 가능한 수준인 **Top-15**를 최종 Rerank 후보 수로 결정하여 사용자 경험 최적화.

### 3. 최종 파이프라인 평가 (Outcome)

#### LLM-as-a-Judge 정량 평가 결과 (4개 지표)
베이스라인 대비 최종 채택된 Hybrid + Reranking 파이프라인의 압도적인 성능 향상을 정량적으로 증명했습니다.

| 파이프라인 | 의미 유사도 | 준법·출처 준수 | 문맥 정확성 | 정답성 |
| :--- | :---: | :---: | :---: | :---: |
| Dense | 0.60 | 0.23 | 0.74 | 0.68 |
| Sparse (BM25) | 0.50 | 0.17 | 0.60 | 0.43 |
| Hybrid | 0.63 | 0.26 | 0.77 | 0.72 |
| **Hybrid + Reranking (최종)** | **0.63** | **0.33** | **0.97** | **0.73** |

* **성과:** 리랭커 도입으로 특히 **문맥 정확성** 지표가 기존 베이스라인 대비 압도적인 수치(0.97)로 상승하여 할루시네이션 및 불완전 판매 리스크를 차단하는 최종 아키텍처로 선정했습니다.

---

## 기술 스택 (Tech Stack)

### Search Engine / DB
![Elasticsearch](https://img.shields.io/badge/Elasticsearch_(Vector_%26_BM25_Hybrid_Search)-005571?style=for-the-badge&logo=elasticsearch&logoColor=white)

### AI/ML & NLP
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white) ![OpenAI](https://img.shields.io/badge/OpenAI_(GPT_API)-412991?style=for-the-badge&logo=openai&logoColor=white)

---

## 프로젝트 구조 (Folder Structure)

```text
rag-testbed/
├── backend/
│   ├── core/
│   │   ├── pipeline/          # 파이프라인 구현체
│   │   ├── retriever/         # 검색기 구현체
│   │   ├── reranker/
│   │   ├── llm/               # LLM 클라이언트
│   │   └── judge/             # 답변 품질 평가
│   ├── config.py
│   └── main.py
├── frontend/
│   └── templates/
├── indexer/                   # PDF 인덱싱 스크립트
├── elasticsearch/             # nori & 사용자 사전 설정
└── data/                      # PDF 파일 위치
```

## 💻 시작하기 (How to Run)

### 1. 저장소 클론 및 환경변수 설정 (.env)
```bash
git clone <repo-url>
cd rag-testbed
cp .env.example .env

2. 가상환경 및 패키지 설치
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

3. Docker 컨테이너 실행 (Elasticsearch)
docker-compose up -d
# nori 플러그인 확인 및 컨테이너 재시작 필요

4. 문서 인덱싱
data/ 폴더에 PDF 파일을 넣은 후 실행합니다.
python -m indexer.ingest --pipeline hybrid_rerank --pdf-dir ./data

5. 서버 실행 및 접속
# 터미널 1 (FastAPI)
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# 터미널 2 (Flask UI)
cd frontend && python app.py

# 실행 완료 후 아래 주소를 브라우저에 입력하세요.
http://localhost:5000
```