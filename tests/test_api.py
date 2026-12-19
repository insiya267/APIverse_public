import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import solver as sol

CAR = "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the distance."


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(sol, "LOG_FILE", str(tmp_path / "attempts.jsonl"))
    monkeypatch.setattr(sol, "BQ_TABLE", "")
    monkeypatch.setattr(sol, "_ask_gemini", lambda prompt: None)     # never hit the network in tests
    main._students.clear()
    return TestClient(main.app)


def solve(client, answer, text=CAR, student="alice", **extra):
    return client.post("/solve", data={"student_answer": str(answer), "question_text": text,
                                       "student_id": student, **extra})


def png_bytes():
    ok, buf = cv2.imencode(".png", np.full((60, 200, 3), 255, np.uint8))
    assert ok
    return buf.tobytes()


def test_home_health_and_equations(client):
    assert "PhysiVerse" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"
    eqs = client.get("/equations").json()
    assert len(eqs) >= 17 and any(e["name"] == "F = ma" for e in eqs)


def test_correct_answer_updates_stats(client):
    r = solve(client, 25)
    assert r.status_code == 200
    body = r.json()
    assert body["is_correct"] and body["error_type"] == "Correct"
    assert body["stats"]["correct_attempts"] == 1
    assert body["stats"]["topics"]["Kinematics"] == 60
    assert body["stats"]["errors"] == {"Calculation Error": 0, "Unit Error": 0, "Conceptual Error": 0}
    assert body["explanation"].count("|||") == 1                    # old "feedback|||practice" contract kept


def test_wrong_answer_is_diagnosed_and_counted(client):
    body = solve(client, 50).json()
    assert not body["is_correct"] and body["error_type"] == "Calculation Error"
    assert "½" in body["diagnosis"] and body["working"] and body["practice"]["problem"]
    assert body["stats"]["errors"]["Calculation Error"] == 1
    assert body["stats"]["topics"]["Kinematics"] == 45


def test_students_do_not_share_stats(client):
    solve(client, 25, student="alice")
    solve(client, 50, student="bob")
    assert client.get("/stats", params={"student_id": "alice"}).json()["correct_attempts"] == 1
    bob = client.get("/stats", params={"student_id": "bob"}).json()
    assert bob["correct_attempts"] == 0 and bob["total_attempts"] == 1
    assert client.get("/stats", params={"student_id": "nobody"}).json()["total_attempts"] == 0
    client.post("/reset", params={"student_id": "alice"})
    assert client.get("/stats", params={"student_id": "alice"}).json()["total_attempts"] == 0


def test_student_id_is_sanitised(client):
    solve(client, 25, student="../../etc/passwd<script>")
    assert "etcpasswdscript" in main._students


@pytest.mark.parametrize("form,needle", [
    ({"student_answer": "5"}, "type the problem"),
    ({"student_answer": "5", "question_text": "   "}, "type the problem"),
    ({"student_answer": "nan", "question_text": "u=0 m/s"}, "finite"),
    ({"student_answer": "inf", "question_text": "u=0 m/s"}, "finite"),
    ({"student_answer": "5", "question_text": "hello there"}, "numbers"),
])
def test_bad_input_gives_422_with_message(client, form, needle):
    r = client.post("/solve", data=form)
    assert r.status_code == 422
    assert needle in r.json()["error"]


def test_failed_attempts_are_not_counted(client):
    client.post("/solve", data={"student_answer": "5", "question_text": "hello", "student_id": "carol"})
    assert client.get("/stats", params={"student_id": "carol"}).json()["total_attempts"] == 0


def test_unsolvable_problem_reports_what_was_understood(client):
    r = client.post("/solve", data={"student_answer": "1", "question_text": "A ball of 5 kg. How fast?"})
    assert r.status_code == 422
    assert any("5 kg" in line for line in r.json()["understood"])


def test_image_upload_goes_through_ocr(client, monkeypatch):
    monkeypatch.setattr(sol, "ocr_text_from_image", lambda images: "u=0 m/s, a=2 m/s^2, t=5 s. Find s.")
    r = client.post("/solve", data={"student_answer": "25", "student_id": "dave"},
                    files={"image": ("q.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["is_correct"]
    assert r.json()["ocr_text"].startswith("u=0")


def test_unreadable_image_and_empty_ocr(client, monkeypatch):
    r = client.post("/solve", data={"student_answer": "1"}, files={"image": ("q.png", b"not an image", "image/png")})
    assert r.status_code == 422 and "readable image" in r.json()["error"]
    monkeypatch.setattr(sol, "ocr_text_from_image", lambda images: "   ")
    r = client.post("/solve", data={"student_answer": "1"}, files={"image": ("q.png", png_bytes(), "image/png")})
    assert r.status_code == 422 and "could not read any text" in r.json()["error"]


def test_oversized_image_rejected(client, monkeypatch):
    monkeypatch.setattr(sol, "MAX_UPLOAD_MB", 0.0001)
    r = client.post("/solve", data={"student_answer": "1"}, files={"image": ("q.png", png_bytes(), "image/png")})
    assert r.status_code == 422 and "larger than" in r.json()["error"]


def test_attempt_is_logged_in_background(client, tmp_path):
    solve(client, 50)
    rows = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    # the seven columns of the original BigQuery table, unchanged
    assert {"timestamp", "concept", "correct_value", "student_value", "error_percent", "accuracy", "error_type"} <= row.keys()
    assert row["accuracy"] is False and row["tag"] == "formula_slip" and row["student_id"] == "alice"


def test_logging_failure_never_breaks_the_request(client, monkeypatch):
    monkeypatch.setattr(sol, "LOG_FILE", "/proc/definitely/not/writable/x.jsonl")
    assert solve(client, 25).status_code == 200


def test_simplify_endpoint_works_offline(client):
    r = client.post("/simplify", json={"concept": "Net force", "kind": "force"})
    assert r.status_code == 200 and "push or a pull" in r.json()["simple_explanation"]
    assert client.post("/simplify", json={}).json()["simple_explanation"]


def test_cors_has_no_credentials(client):
    r = client.get("/health", headers={"Origin": "http://example.com"})
    assert r.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in r.headers


def test_service_starts_without_ocr_ai_or_bigquery():
    # the old code imported easyocr / genai / bigquery at import time and crashed without them
    import importlib, sys
    assert "easyocr" not in sys.modules and "google.cloud.bigquery" not in sys.modules
    importlib.reload(sol)
