PHYSICS_VARIABLES = {
    "u": "Initial velocity", "v": "Final velocity", "a": "Acceleration", "t": "Time", "len": "Distance", "s": "Displacement",
    "F": "Net force", "m1": "Mass 1", "m2": "Mass 2", "g": "Gravity",
    "W": "Work", "E": "Energy", "KE": "Kinetic Energy", "PE": "Potential Energy", "P": "Power",
    "f": "Focal length", "u_o": "Object distance", "v_o": "Image distance",
    "q1": "Charge 1", "q2": "Charge 2", "I": "Current", "V": "Voltage", "R": "Resistance"
}

# HARDCODED TOPIC MAP
TOPIC_MAP = {
    "u": "Kinematics", "v": "Kinematics", "a": "Kinematics", "t": "Kinematics", "len": "Kinematics", "s": "Kinematics",
    "F": "Forces", "m1": "Forces", "m2": "Forces", "g": "Forces", "p": "Forces",
    "W": "Energy", "E": "Energy", "KE": "Energy", "PE": "Energy", "P": "Energy",
    "f": "Optics", "u_o": "Optics", "v_o": "Optics",
    "I": "Electricity", "V": "Electricity", "R": "Electricity", "q1": "Electricity", "q2": "Electricity"
}

import easyocr, cv2, re, numpy as np
from pint import UnitRegistry
from google import genai
from google.cloud import bigquery
import os
from datetime import datetime, timezone

# --- CREDENTIALS ---
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "apiverse-485315-a90c750948ee.json"

try:
    bq_client = bigquery.Client()
except:
    print("⚠️ BigQuery Client failed to start.")
    bq_client = None

client = genai.Client(api_key="AIzaSyCQDyz1FJENmv_eskYTSC12jsVUdHr3FDs")

G = 6.67 * (10**-11)
k = 8.99
reader = easyocr.Reader(['en'], gpu=False)
ureg = UnitRegistry()
OCR_MAP = {'O': '0', 'o': '0', 'I': '1', 'l': '1', 'S': '5', 's': '5', 'B': '8', 'G': '6', 'Z': '2', 'z': '2'}

def preprocess_image(path_or_bytes, show=False):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        nparr = np.frombuffer(path_or_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(path_or_bytes, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError("Image not found")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def ocr_text_from_image(np_img):
    img_rgb = cv2.cvtColor(np_img, cv2.COLOR_GRAY2RGB)
    result = reader.readtext(img_rgb, detail=0)
    return "\n".join(result) if result else ""

def normalize_ocr_text(text):
    t = text
    t = t.replace('mls', 'm/s').replace('m1s', 'm/s').replace('mIs','m/s')
    t = t.replace('m/s2', 'm/s^2').replace('m/s?', 'm/s^2')
    t = re.sub(r'(?<=\d)([OoIlSBGZ])', lambda m: OCR_MAP[m.group(1)], t)
    t = re.sub(r'([OoIlSBGZ])(?=\d)', lambda m: OCR_MAP[m.group(1)], t)
    return t

def find_number_unit_pairs(text):
    pattern = re.compile(r"([\-]?[0-9]+(?:[.,][0-9]+)?)\s*([a-zA-Z°/^\*\d\-\+]+)?", re.IGNORECASE)
    matches = []
    for m in pattern.finditer(text):
        try:
            val = float(m.group(1).replace(",", "."))
            unit = (m.group(2) or "").strip()
            matches.append((val, unit))
        except: pass
    if "rest" in text.lower() or "stationary" in text.lower():
        matches.append((0.0, "m/s"))
    return matches

def get_topic(variable):
    return TOPIC_MAP.get(variable, "General Physics")

def get_ai_explanation(concept, correct_value, user_value):
    try:
        error_percent = ((user_value - correct_value) / correct_value) * 100
    except: error_percent = 0.0

    # --- UPDATED PROMPT WITH SPLITTER ---
    prompt = f"""
    You are an AI physics tutor.
    Concept: {concept}
    Correct: {correct_value}
    Student Answer: {user_value}
    
    Task:
    1. Explain the mistake in 2 encouraging sentences.
    2. WRITE EXACTLY THIS SEPARATOR: |||
    3. Create a short "Similar Practice Problem" (just the question) with slightly different numbers.
    
    Do not use markdown headers (like ###). Keep it clean.
    """
    
    try:
        response = client.models.generate_content(model="models/gemini-2.5-flash", contents=prompt)
        return response.text
    except Exception as e:
        print(f"AI Error: {e}")
        return "⚠️ AI is resting.|||Try calculating the value again using the standard formula!"

def get_simple_explanation(concept):
    try:
        prompt = f"Explain '{PHYSICS_VARIABLES.get(concept, concept)}' to a 10-year-old. Max 2 sentences."
        response = client.models.generate_content(model="models/gemini-2.5-flash", contents=prompt)
        return response.text
    except: return "Imagine you are playing a video game! Physics just helps us understand the rules."

def classify_error(correct, user):
    if abs(user - correct) < 0.05 * abs(correct): return "Correct"
    if correct == 0: return "Calculation Error" 
    ratio = user / correct
    if 9.9 < ratio < 10.1 or 0.09 < ratio < 0.11 or 99 < ratio < 101: return "Unit Error"
    if 0.5 < ratio < 1.5: return "Calculation Error"
    return "Conceptual Error"

def log_attempt_to_bigquery(concept, correct, user, accuracy_bool, error_type):
    if not bq_client: return 
    try: error_percent = abs((user - correct) / correct) * 100
    except: error_percent = 0.0
    
    table_id = "apiverse-485315.apiverse_logs.Main"
    row = [{
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "concept": str(concept),
        "correct_value": float(correct),
        "student_value": float(user),        
        "error_percent": float(error_percent),
        "accuracy": bool(accuracy_bool),
        "error_type": str(error_type)
    }]

    try:
        job_config = bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
        job = bq_client.load_table_from_json(row, table_id, job_config=job_config)
        job.result()
    except Exception as e: print(f"BQ Failed: {e}")