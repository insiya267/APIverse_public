# What changed (cleanup of APIverse_public)

The idea is untouched: **diagnose *why* a student's answer is wrong, and track the repeated mistakes.**
The physics engine decides right/wrong/why; Gemini is now only an optional paraphraser.

## ⚠️ Action required (not fixable by code)
* The old repo contained a **Google Cloud service-account private key** (`apiverse-485315-a90c750948ee.json`) and a **Gemini API key**
  (hard-coded in `tempCodeRunnerFile.py`; `solver.py` itself was already blanked, but older commits may still contain it). They are in git history. The repo owner must **delete the service-account key in Google Cloud Console
  (IAM -> Service accounts -> Keys) and regenerate the Gemini key**. Deleting the file is not enough.
* Delete from the repo: `apiverse-485315-a90c750948ee.json`, `tempCodeRunnerFile.py` (`git rm` both).

## Security / config
* No secrets in code. Config from env vars / `.env` (see `.env.example`); `.gitignore` added.
* CORS: `*` + credentials (invalid combination) -> `*` without credentials, configurable.
* Upload size limit, image validation, finite-number validation, sanitised student id.

## Bugs fixed
| Was | Now |
|---|---|
| OCR clean-up turned `5s` into `55`, `s`->`5` everywhere | letters become digits only when clearly inside a number |
| `k = 8.99` in `solver.py` vs `8.99e9` in `Unit_Formulas.py` | one `K`, one `G`, one `GRAVITY` |
| Unknown variable reported as a category (`vel`, `len`) so topic = "General Physics" and description = "Target Variable" | real symbol + description + topic per equation |
| `V = I R` registered with `v/i/r` but units produced `V/I/R` -> never matched | fixed (equations are one table now) |
| `g = GM/r²` in catalogue but no solver -> HTTP 500 | solvable |
| Energy topic existed but had no equations (radar axis could never move) | `W=Fs`, `KE=½mv²`, `PE=mgh`, `P=W/t`, `W=mg` added |
| First equation that fit was used blindly | question is read ("Find the final velocity", `Find v:`, `s = ?`); best match chosen; assumption reported |
| "initial/final", "starts from rest" ignored; any "rest" -> 0 m/s | roles from words; "comes to rest" = final 0, "from rest" = initial 0 |
| Correct answer `0` could never be marked correct; ZeroDivision paths | handled |
| Negative sqrt / impossible values crashed (500) | clean 422 with explanation |
| Frontend said "correct" at <2 % error, backend at 5 % | frontend uses backend's `is_correct` |
| `formData.append("image", undefined)` sent the string "undefined" | validated before sending |
| `async def` endpoint did OCR/AI/BigQuery on the event loop; BigQuery job blocked the response | sync endpoint (thread pool); logging in a background task |
| `easyocr`, `genai`, `bigquery` imported at start-up (app crashed without them; slow boot) | lazy / optional |
| One global `STATS` dict for every student; errors started at 1 | per-student stats, start at 0, charts handle "no data" |
| Hard-coded `http://127.0.0.1:8000` in the page | same-origin; page served by the backend |
| Static cheat sheet that listed formulas the engine lacked | built from `/equations` |
| `requirements.txt`: both OpenCV builds, unused pytesseract/pint, wrong Gemini package, blank lines | corrected; optional extras split out |
| Stale duplicate `tempCodeRunnerFile.py`, dead `ureg`, `bare except:` | removed / narrowed |

## Improved (same spirit)
* **Diagnosis is much richer and deterministic**: unit/prefix slips (×10ⁿ, km/h↔m/s, min/h↔s), sign, dropped/extra ×2, forgot square / square root,
  inverted fraction, and *formula-specific slips* (each equation lists its usual wrong versions; the engine re-evaluates them with the student's numbers).
* Answers accepted in SI **or** the unit used in the question (cm, µC, km/h...); other valid roots accepted (e.g. both times of a quadratic).
* Worked solution, "what I read" list (makes OCR mistakes visible), practice problem generated **by the engine** with a known answer
  (Gemini may re-word it but any changed number is rejected).
* "Explain like I'm 10" has real offline explanations for every quantity.
* `/solve` response keeps all old keys (`explanation` is still `feedback|||problem`).

## OCR for electricity problems (follow-up)
Reproduced with the real EasyOCR (English model has no Ω / µ glyphs, so it invents `Q`, `0`, `HC`, `NC`...). Fixes:
Ω / µ / mA / C repairs (see README), reading order rebuilt from bounding boxes, two preprocessing passes (best parse wins),
`each`, lost decimal points (flagged with ⚠, resistances excluded because a lone `0` there is usually the word "a"),
`0n/0f` -> `on/of`, garbled keywords (`held` -> `field`) for "what to find". 32 generated images: 6/32 correct before, 30/32 after.
Tests: `tests/test_ocr.py` (strings are real EasyOCR output).

## Things you might want to know
* BigQuery rows keep the original 7 columns; `concept` is now a readable name ("Final velocity") instead of tokens like `vel`.
  Local log: `logs/attempts.jsonl` (extra fields: equation, topic, mistake tag, student id).
* The UI still says "PhysiVerse" while the repo/GCP project say "APIverse" - left as is.
* Tests: `pip install -r requirements-dev.txt && pytest` (165 tests, incl. a round-trip: generated practice problem -> parser -> solver -> same answer).
