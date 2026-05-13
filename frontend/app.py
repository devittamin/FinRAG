import os
import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000")
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "dev-secret-key")

HEADERS = {
    "Content-Type": "application/json",
    "X-API-Key": API_SECRET_KEY,
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    try:
        resp = requests.post(
            f"{FASTAPI_URL}/chat",
            json=data,
            headers=HEADERS,
            timeout=120,
        )
        # 응답 텍스트가 비어있는 경우 처리
        if not resp.text:
            return jsonify({"error": "FastAPI 빈 응답"}), 500
        return jsonify(resp.json()), resp.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "FastAPI 서버에 연결할 수 없습니다."}), 503
    except ValueError as e:
        # JSON 파싱 실패 시 원본 텍스트도 함께 반환
        return jsonify({"error": f"JSON 파싱 실패: {str(e)}", "raw": resp.text[:200]}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/config", methods=["GET"])
def get_config():
    """FastAPI /config 조회 프록시"""
    try:
        resp = requests.get(
            f"{FASTAPI_URL}/config",
            headers=HEADERS,
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "FastAPI 서버에 연결할 수 없습니다."}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/config", methods=["POST"])
def update_config():
    """FastAPI /config 변경 프록시"""
    data = request.get_json()
    try:
        resp = requests.post(
            f"{FASTAPI_URL}/config",
            json=data,
            headers=HEADERS,
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "FastAPI 서버에 연결할 수 없습니다."}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    """FastAPI /health 프록시"""
    try:
        resp = requests.get(
            f"{FASTAPI_URL}/health",
            headers=HEADERS,
            timeout=5,
        )
        return jsonify(resp.json()), resp.status_code
    except Exception:
        return jsonify({"status": "fastapi_unreachable"}), 503


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)