# How to label

Run everything from the project folder in PowerShell. Labels save to `data/annotations/` after every change.
Back that folder up now and then: it is the one thing that cannot be regenerated.

## Before you start
- Read `docs/ANNOTATION_GUIDELINES.md`.
- Review the interest statements in `data/queries.json`. If you change any, run
  `.\.venv\Scripts\python.exe scripts\build_pool.py` **before** judging.
- Do not open the 25 test postings in the app until they are labeled. The app shows model predictions.
- Do not rebuild `postings.jsonl` after labeling starts.

## 1. Skill spans (25 postings, about 12,000 words)
```powershell
.\.venv\Scripts\python.exe tools\label_server.py --annotator a1
```
Open http://127.0.0.1:8765/annotate

| Action | Key |
|---|---|
| Select words | drag, or click then Shift+click |
| Label as KNOWLEDGE / SKILL | K / S |
| Delete a label | click it, then Delete |
| Undo | Ctrl+Z |
| Mark the posting done | D |
| Previous / next posting | [ / ] |

Only postings marked done are used for scoring. If the status says NOT SAVED, keep the page open and restart the tool.

## 2. Second annotator (5 postings, about 2,400 words)
The five were drawn at random with a fixed seed. The second person works alone, using only the guidelines.
```powershell
.\.venv\Scripts\python.exe tools\label_server.py --annotator a2 --postings 3901946394,3902308715,3904981902,3901345525,3904574621
```
When you have both finished these five, and **before** you discuss them, measure agreement and keep the output for the report:
```powershell
.\.venv\Scripts\python.exe tools\label_server.py --agreement a1raw a2
```
`spans_a1raw.json` is the first annotator's original labels, before the consistency review that produced `spans_a1.json`.
Agreement uses the original so both sides are independent first passes. Do not edit `spans_a1raw.json`.
Then settle the differences in `spans_a1.json` (a1). That becomes the gold standard.

## 3. Search relevance (206 pairs)
Same tool, at http://127.0.0.1:8765/judge. Press 1 for relevant or 0 for not relevant.

## 4. Scores
```powershell
.\.venv\Scripts\python.exe scripts\eval_extraction.py --mode internship --annotations data\annotations\spans_a1.json
.\.venv\Scripts\python.exe scripts\eval_retrieval.py --annotator a1
```
