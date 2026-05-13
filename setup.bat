@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

set PYTHON_VERSION=3.12.10
set PROJECT_DIR=%~dp0
set VENV_DIR=%PROJECT_DIR%venv
set PYTHON_EMBED_URL=https://www.python.org/ftp/python/%PYTHON_VERSION%/python-%PYTHON_VERSION%-amd64.exe
set PYTHON_INSTALLER=%TEMP%\python-%PYTHON_VERSION%-installer.exe

echo ===========================================
echo  FinRAG Testbed 환경 설정 스크립트
echo ===========================================
echo.

:: ── 1. Python 3.12.10 확인 및 설치 ──────────────────────────────────
echo [1/3] Python %PYTHON_VERSION% 확인 중...

py -%PYTHON_VERSION% --version > nul 2>&1
if %errorlevel% neq 0 (
    echo Python %PYTHON_VERSION% 미설치. 다운로드 및 설치를 시작합니다...
    curl -L -o "%PYTHON_INSTALLER%" "%PYTHON_EMBED_URL%"
    if %errorlevel% neq 0 (
        echo [오류] Python 다운로드 실패. 인터넷 연결을 확인하세요.
        pause
        exit /b 1
    )
    "%PYTHON_INSTALLER%" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
    if %errorlevel% neq 0 (
        echo [오류] Python 설치 실패.
        pause
        exit /b 1
    )
    del "%PYTHON_INSTALLER%"
    echo Python %PYTHON_VERSION% 설치 완료.
) else (
    echo Python %PYTHON_VERSION% 확인됨.
)

:: ── 2. venv 생성 ─────────────────────────────────────────────────────
echo.
echo [2/3] 가상환경 확인 중...

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo 가상환경 생성 중...
    py -%PYTHON_VERSION% -m venv "%VENV_DIR%"
    if %errorlevel% neq 0 (
        echo [오류] 가상환경 생성 실패.
        pause
        exit /b 1
    )
    echo 가상환경 생성 완료.
) else (
    echo 가상환경 확인됨.
)

call "%VENV_DIR%\Scripts\activate.bat"

:: ── 3. requirements.txt 설치 ─────────────────────────────────────────
echo.
echo [3/3] 패키지 설치 중... (torch, FlagEmbedding 등으로 수분 이상 소요될 수 있습니다)

pip install -r "%PROJECT_DIR%requirements.txt"
if %errorlevel% neq 0 (
    echo [오류] 패키지 설치 실패.
    pause
    exit /b 1
)

:: ── 완료 및 다음 단계 안내 ───────────────────────────────────────────
echo.
echo ===========================================
echo  환경 설정 완료
echo ===========================================
echo.
echo 이제 아래 순서대로 터미널에서 직접 실행하세요.
echo.
echo ---- 1. .env 설정 ----------------------------------------
echo   .env.example 을 복사해 .env 로 저장 후 API 키 입력
echo   copy .env.example .env
echo.
echo ---- 2. Docker Desktop 시작 후 Elasticsearch 실행 --------
echo   docker-compose up -d
echo.
echo   (최초 실행 시 이미지 pull로 수분 소요)
echo   ES 상태 확인: curl http://localhost:9200
echo.
echo ---- 3. nori 플러그인 설치 (최초 1회만) ------------------
echo   docker exec es_rag bin/elasticsearch-plugin install analysis-nori
echo   docker restart es_rag
echo.
echo ---- 4. 가상환경 활성화 ----------------------------------
echo   venv\Scripts\activate
echo.
echo ---- 5. PDF 인덱싱 (파이프라인별 1회) --------------------
echo   python -m indexer.ingest --pipeline hybrid_rerank --pdf-dir ./data
echo   python -m indexer.ingest --pipeline hybrid_rag     --pdf-dir ./data
echo   python -m indexer.ingest --pipeline dense_rag      --pdf-dir ./data
echo.
echo ---- 6. FastAPI 서버 실행 (터미널 1) ---------------------
echo   uvicorn backend.main:app --host 0.0.0.0 --port 8000
echo.
echo ---- 7. Flask 서버 실행 (터미널 2) -----------------------
echo   cd frontend
echo   python app.py
echo.
echo ---- 8. 브라우저 접속 ------------------------------------
echo   http://localhost:5000
echo.
echo ===========================================
echo.
pause