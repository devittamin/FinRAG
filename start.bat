@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

set PYTHON_VERSION=3.12.10
set PROJECT_DIR=%~dp0
set VENV_DIR=%PROJECT_DIR%venv
set PYTHON_EMBED_URL=https://www.python.org/ftp/python/%PYTHON_VERSION%/python-%PYTHON_VERSION%-amd64.exe
set PYTHON_INSTALLER=%TEMP%\python-%PYTHON_VERSION%-installer.exe

echo ===========================================
echo  FinRAG Testbed 시작 스크립트
echo ===========================================
echo.

:: ── 1. Python 3.12.10 확인 및 설치 ──────────────────────────────────
echo [1/5] Python %PYTHON_VERSION% 확인 중...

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
echo [2/5] 가상환경 확인 중...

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
echo [3/5] 패키지 설치 중... (시간이 걸릴 수 있습니다)

pip install -r "%PROJECT_DIR%requirements.txt" --quiet
if %errorlevel% neq 0 (
    echo [오류] 패키지 설치 실패.
    pause
    exit /b 1
)
echo 패키지 설치 완료.

:: ── 4. Docker Compose 실행 ───────────────────────────────────────────
echo.
echo [4/5] Elasticsearch 시작 중...

docker info > nul 2>&1
if %errorlevel% neq 0 (
    echo Docker Desktop이 실행되지 않았습니다. 자동 시작합니다...
    start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"

    echo Docker Desktop 준비 대기 중...
    set DOCKER_READY=0
    for /L %%i in (1,1,24) do (
        if !DOCKER_READY! equ 0 (
            docker info > nul 2>&1
            if !errorlevel! equ 0 (
                set DOCKER_READY=1
                echo Docker Desktop 준비 완료.
            ) else (
                echo   대기 중... [%%i/24]
                timeout /t 5 /nobreak > nul
            )
        )
    )

    if !DOCKER_READY! equ 0 (
        echo [오류] Docker Desktop이 2분 내에 시작되지 않았습니다.
        pause
        exit /b 1
    )
) else (
    echo Docker Desktop 확인됨.
)

cd /d "%PROJECT_DIR%"
docker-compose up -d
if %errorlevel% neq 0 (
    echo [오류] Docker Compose 실행 실패.
    pause
    exit /b 1
)

:: ES 헬스체크 - 실제로 응답할 때까지 대기 (최대 3분)
echo Elasticsearch 준비 대기 중... (이미지 최초 다운로드 시 수 분 소요될 수 있습니다)
set ES_READY=0
for /L %%i in (1,1,36) do (
    if !ES_READY! equ 0 (
        curl -s http://localhost:9200 > nul 2>&1
        if !errorlevel! equ 0 (
            set ES_READY=1
            echo Elasticsearch 준비 완료.
        ) else (
            echo   대기 중... [%%i/36]
            timeout /t 5 /nobreak > nul
        )
    )
)

if !ES_READY! equ 0 (
    echo [오류] Elasticsearch가 3분 내에 시작되지 않았습니다.
    pause
    exit /b 1
)

:: ── 5. FastAPI 실행 ──────────────────────────────────────────────────
echo.
echo [5/5] 서버 시작 중...

start "FastAPI" cmd /k "cd /d %PROJECT_DIR% && call venv\Scripts\activate.bat && uvicorn backend.main:app --host 0.0.0.0 --port 8000"

echo FastAPI 시작 대기 중 (5초)...
timeout /t 5 /nobreak > nul

:: ── Flask 실행 ───────────────────────────────────────────────────────
start "Flask" cmd /k "cd /d %PROJECT_DIR%\frontend && call ..\venv\Scripts\activate.bat && python app.py"

echo Flask 시작 대기 중 (3초)...
timeout /t 3 /nobreak > nul

:: ── 브라우저 열기 ────────────────────────────────────────────────────
echo.
echo 브라우저를 엽니다...
start http://127.0.0.1:5000/

echo.
echo ===========================================
echo  모든 서비스가 시작되었습니다.
echo  FastAPI : http://localhost:8000
echo  Flask UI: http://localhost:5000
echo ===========================================
echo.
pause