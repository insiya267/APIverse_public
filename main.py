import Unit_Formulas as rn
import Bind_Values as bindnew1
import solver as sol
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="APIverse Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global stats for real-time dashboard
STATS = {
    "total_attempts": 0,
    "correct_attempts": 0,
    "errors": {"Calculation Error": 1, "Unit Error": 1, "Conceptual Error": 1},
    "topics": {
        "Kinematics": 50,
        "Forces": 50,
        "Energy": 50,
        "Optics": 50,
        "Electricity": 50
    }
}

def solve_problem(student_answer, image_bytes=None, text_input=None):
    # 1. Input Handling
    if text_input: ocr_text = text_input
    elif image_bytes:
        image = sol.preprocess_image(image_bytes)
        ocr_text = sol.ocr_text_from_image(image)
    else: return {"error": "No input provided."}

    # 2. Extract & Solve
    norm_text = sol.normalize_ocr_text(ocr_text)
    pairs = sol.find_number_unit_pairs(norm_text)
    normalized_pairs = [(v, rn.normalize_unit(u)) for v, u in pairs]
    values, solvable_equations = rn.classify(normalized_pairs)

    if not solvable_equations:
        return {"error": "No solvable equation found. Try typing: u=0 m/s, t=5 s, s=100 m"}

    eq = solvable_equations[0]
    correct_value = bindnew1.solve_equation(eq["equation"], values, eq["unknown"])

    # 3. Error Analysis
    try:
        error_percent = abs((student_answer - correct_value) / correct_value) * 100
    except ZeroDivisionError:
        error_percent = 0.0

    error_type = sol.classify_error(correct_value, student_answer)
    is_correct = (error_type == "Correct")

    # 4. Update Global Stats
    STATS["total_attempts"] += 1
    if is_correct: STATS["correct_attempts"] += 1
    else: STATS["errors"][error_type] = STATS["errors"].get(error_type, 0) + 1

    # --- 5. GET TOPIC SAFELY (Works without AI) ---
    topic = sol.get_topic(eq["unknown"])
    
    # Update Topic Scores
    if is_correct:
        STATS["topics"][topic] = min(100, STATS["topics"].get(topic, 50) + 10)
    else:
        STATS["topics"][topic] = max(0, STATS["topics"].get(topic, 50) - 5)

    # 6. Get AI Explanation (Has fail-safe inside solver.py)
    explanation = sol.get_ai_explanation(eq["unknown"], correct_value, student_answer)

    # 7. LOG TO BIGQUERY
    sol.log_attempt_to_bigquery(
        concept=eq["unknown"], # Pass variable, solver converts to topic if needed
        correct=correct_value,
        user=student_answer,
        accuracy_bool=is_correct,
        error_type=error_type
    )

    return {
        "target": {
            "variable": eq["unknown"],
            # Safety check: if unknown variable isn't in map, show variable name
            "description": sol.PHYSICS_VARIABLES.get(eq["unknown"], "Target Variable")
        },
        "equation_used": eq["equation"],
        "correct_answer": correct_value,
        "student_answer": student_answer,
        "error_percentage": round(error_percent, 2),
        "explanation": explanation,
        "raw_concept": eq["unknown"],
        "topic": topic,  # Sending topic to frontend
        "error_type": error_type,
        "stats": STATS
    }

@app.post("/solve")
async def solve(
    student_answer: float = Form(...),
    image: UploadFile = File(None),
    question_text: str = Form(None)
):
    if question_text and question_text.strip():
        return solve_problem(student_answer, text_input=question_text)
    elif image:
        return solve_problem(student_answer, image_bytes=await image.read())
    else:
        return {"error": "Please provide input."}

class SimplifyRequest(BaseModel):
    concept: str

@app.post("/simplify")
def simplify(data: SimplifyRequest):
    simple_text = sol.get_simple_explanation(data.concept)
    return {"simple_explanation": simple_text}
