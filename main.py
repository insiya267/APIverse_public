"""
main.py - APIverse backend (FastAPI)

Run:   uvicorn main:app --reload        then open http://127.0.0.1:8000

The same server also serves the dashboard (index.html), so the page and the API
share an origin and there is nothing to configure.
"""
import copy
import math
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import solver as sol
import Unit_Formulas as uf

app = FastAPI(title="APIverse Backend")

# CORS only matters if the page is hosted somewhere else than this server.
# Comma-separated list in APIVERSE_CORS_ORIGINS; no cookies are used, so no credentials.
_origins = [o.strip() for o in os.getenv("APIVERSE_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

# --------------------------------------------------------------------------
# Per-student analytics (in memory; resets when the server restarts)
# --------------------------------------------------------------------------
ERROR_TYPES = ["Calculation Error", "Unit Error", "Conceptual Error"]
MAX_STUDENTS = 1000
_stats_lock = threading.Lock()
_students: "OrderedDict[str, dict]" = OrderedDict()


def _new_stats() -> dict:
    return {
        "total_attempts": 0,
        "correct_attempts": 0,
        "errors": {e: 0 for e in ERROR_TYPES},
        "topics": {t: 50 for t in uf.TOPICS},        # mastery starts at a neutral 50
    }


def _clean_id(student_id: Optional[str]) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", student_id or "")[:64] or "default"


def _stats_for(sid: str) -> dict:
    """Caller must hold _stats_lock."""
    if sid not in _students:
        _students[sid] = _new_stats()
        while len(_students) > MAX_STUDENTS:
            _students.popitem(last=False)
    _students.move_to_end(sid)
    return _students[sid]


def _record(sid: str, result: dict) -> dict:
    with _stats_lock:
        st = _stats_for(sid)
        st["total_attempts"] += 1
        topic = result["topic"]
        if result["is_correct"]:
            st["correct_attempts"] += 1
            st["topics"][topic] = min(100, st["topics"].get(topic, 50) + 10)
        else:
            st["errors"][result["error_type"]] = st["errors"].get(result["error_type"], 0) + 1
            st["topics"][topic] = max(0, st["topics"].get(topic, 50) - 5)
        return copy.deepcopy(st)


def _fail(message: str, status: int = 422, **extra) -> JSONResponse:
    # "error" key kept so older clients that look for it keep working
    return JSONResponse({"error": message, **extra}, status_code=status)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "ai_enabled": bool(sol.GEMINI_API_KEY),
            "bigquery_enabled": bool(sol.BQ_TABLE)}


@app.get("/equations")
def equations():
    """Everything the engine understands (the dashboard's cheat sheet is built from this)."""
    return uf.equation_catalogue()


@app.post("/solve")
def solve(
    background: BackgroundTasks,
    student_answer: float = Form(...),
    image: Optional[UploadFile] = File(None),
    question_text: Optional[str] = Form(None),
    student_id: str = Form("default"),
):
    # plain `def` (not async): OCR / AI calls block, so FastAPI runs them in a worker thread
    if not math.isfinite(student_answer):
        return _fail("Student answer must be a finite number.")

    ocr_text = None
    try:
        if question_text and question_text.strip():
            text = question_text.strip()
        elif image is not None and image.filename:
            data = image.file.read(int(sol.MAX_UPLOAD_MB * 1024 * 1024) + 1)
            text = ocr_text = sol.ocr_text_from_image(sol.preprocess_image(data))
            if not text.strip():
                return _fail("I could not read any text in that image. Try a sharper photo, or type the problem.")
        else:
            return _fail("Please type the problem or upload an image of it.")
        result = sol.solve_problem(text, student_answer)
    except sol.ProblemError as exc:
        return _fail(exc.message, understood=exc.understood, ocr_text=ocr_text)

    sid = _clean_id(student_id)
    result["stats"] = _record(sid, result)
    result["ocr_text"] = ocr_text
    background.add_task(sol.log_attempt, dict(result), sid)      # after the response is sent
    return result


@app.get("/stats")
def stats(student_id: str = "default"):
    with _stats_lock:
        return copy.deepcopy(_stats_for(_clean_id(student_id)))


@app.post("/reset")
def reset(student_id: str = "default"):
    with _stats_lock:
        _students[_clean_id(student_id)] = _new_stats()
        return copy.deepcopy(_students[_clean_id(student_id)])


class SimplifyRequest(BaseModel):
    concept: str = Field("", max_length=100)
    kind: str = Field("", max_length=30)


@app.post("/simplify")
def simplify(data: SimplifyRequest):
    return {"simple_explanation": sol.get_simple_explanation(data.concept, data.kind)}


if __name__ == "__main__":          # python main.py
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), reload=False)
