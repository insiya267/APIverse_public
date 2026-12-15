# APIverse

> The core issue is not a lack of practice. Students often solve many problems, yet they still struggle in exams. The real problem is that students do not clearly understand what exactly they are doing wrong. Most learning platforms only provide static explanations, fixed question banks, and binary feedback like right or wrong. This leads to rote memorization instead of conceptual understanding, and students keep repeating the same mistakes without realizing the underlying misconception.

APIverse answers that with **diagnosis, not just grading**. A student submits a physics problem
(typed or photographed) and their answer. APIverse solves it with a real physics engine, then tells them
**what kind of mistake produced their number** - and tracks which mistakes they keep repeating.

## The one design rule

| Job | Who does it |
|---|---|
| Is the answer right? What is the correct value? | **The physics engine** (sympy, deterministic) |
| *Why* is it wrong? (sign, unit slip, forgot the ½, forgot the square root...) | **The physics engine** - it re-evaluates the formula with the student's own numbers and compares |
| Friendlier wording of the feedback | *Optional* Gemini. If it is missing, slow, or changes any number, it is ignored |

That is the difference from "just ask a chatbot": a chatbot can be confidently wrong, and it cannot tell you
*which* misconception your number came from. Here the verdict is reproducible and never depends on an LLM.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>. Type e.g.

```
A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the distance.
```
with the answer `50`, and you get: *"it looks like you forgot the ½ in ½at²"*, plus a worked solution and a fresh practice problem.
Terse input works too: `u=0 m/s, t=5 s, s=100 m`.

**Optional extras** (`pip install -r requirements-optional.txt`, then fill in `.env`; see `.env.example`):
Gemini wording, BigQuery logging. Without them everything still works; attempts are logged to `logs/attempts.jsonl`.

## What it understands

* **Units** - `m/s`, `m/s2`, `m/s^2`, `km/h`, `cm`, `mm`, `g`, `kg`, `µC`, `mA`, `kΩ`, `min`, `hours`, "meters per second"...
  everything is converted to SI internally, and OCR-style noise (`mls`, `l0`, `5s`) is handled.
  Words that merely *look* like units (`in`, `at`, `cars`) are ignored on purpose.
* **Equations** (see the cheat sheet in the app, or `GET /equations`):
  kinematics (`v=u+at`, `s=ut+½at²`, `v²−u²=2as`), forces (`F=ma`, `W=mg`, Newton's gravitation, `g=GM/r²`),
  energy (`W=Fs`, `KE=½mv²`, `PE=mgh`, `P=W/t`), optics (`1/f=1/v+1/u`, `M=v/u`; "real is positive" sign convention),
  electricity (`V=IR`, Coulomb's law, `E=F/q`, `V=kq/r`, `E=V/d`).
* **The question** - "Find the final velocity", "How long...", "What is the current", `s = ?` or `Find v:` pick the unknown.
  Words like *initial / final / focal / object / image* and "starts from rest" / "comes to rest" assign the right role to each number.
  If it cannot tell what you want it says which one it assumed.

## What it can diagnose

Unit / prefix slips (×10ⁿ, km/h↔m/s, min/h↔s), sign errors, a dropped or extra factor of 2, forgotten square or square root,
inverted fractions, and **formula-specific slips** such as "forgot the ½ in ½at²", "did not square the distance in F = Gm₁m₂/r²",
"used V = I/R". These slips live next to each equation in `Unit_Formulas.py`, so the misconception library grows with the catalogue.
Buckets shown on the dashboard: **Calculation / Unit / Conceptual Error**.

## Reading photos (OCR) - what to expect

EasyOCR's English model has **no glyph for Ω or µ**, so it writes `Q`, `0`, `O`, `kQ2` or `HC` instead. APIverse repairs the usual ones
(`4 Q resistor` → 4 Ω, `3 kQ2` → 3 kΩ, `2 HC` → 2 µC, `2 MA` → 2 mA, `2 €` → 2 C, `6 Nacts` → 6 N), rebuilds reading order from the
box positions (a stray unit box no longer ends up at the end of the text), understands "1 µC **each**", and runs the image through two
preprocessings (grayscale and thresholded), keeping the first one that parses into a solvable problem.

Measured with the real EasyOCR on 32 generated electricity problems (printed text, clean and blurry/noisy "photo" versions): the correct
answer came out for **6** of 32 before these fixes and **30** of 32 after. That is printed text only - handwriting was not measured and will be weaker.

Known limits: a lost decimal point that leaves a plausible number (`1.5 V` read as `15 V`) cannot be detected, and heavily garbled units
(`N/C` read as `NIC`) are reported as "could not solve" rather than guessed. **Always glance at "What I read from your problem"** - it lists every
number and unit the engine used, and marks guesses with ⚠. Tight crops, even light and typed "ohm" / "uC" give the best results.

## Project layout

| File | Role |
|---|---|
| `Unit_Formulas.py` | unit parser, equation catalogue (+ known student slips), equation matcher |
| `Bind_Values.py` | solves any equation for any unknown (sympy), worked solution, evaluates "wrong formula" variants |
| `solver.py` | OCR, reading the problem, **diagnosis**, practice-problem generator, optional Gemini, logging |
| `main.py` | FastAPI app + per-student analytics; also serves `index.html` |
| `index.html` | dashboard |
| `tests/` | `pytest` suite (`pip install -r requirements-dev.txt && pytest`) |

### Adding an equation
Add one `Equation(...)` to `EQUATIONS` in `Unit_Formulas.py`: a sympy string, the variables with their physical *kind*, and (optionally)
the usual wrong versions. No new solver code is needed; it appears in the cheat sheet automatically.

## API

`POST /solve` (form: `student_answer`, `question_text` *or* `image`, optional `student_id`) · `GET /equations` · `GET /stats?student_id=` ·
`POST /reset` · `POST /simplify` · `GET /health` · interactive docs at `/docs`.
Errors are real HTTP 422s with an `error` message and what was understood (`understood`).

## Security note

Never commit keys. Config comes from environment variables / `.env` (git-ignored). If a key was ever committed,
**rotating it is the only real fix** - deleting the file does not remove it from git history.

## Known limits (on purpose or not yet)

* Single-concept school problems: one formula per question, no multi-step chains.
* Optics uses the *real-is-positive* convention; Cartesian-sign problems will be flagged as a sign-convention slip.
* Analytics are in memory (per student id, reset on restart); the JSONL / BigQuery log is the durable record.
* OCR quality depends on the photo; the dashboard shows what was read so mistakes are visible.
