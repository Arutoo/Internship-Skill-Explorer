# Internship Skill Explorer

Extracts skills from English tech and data internship postings, shows how often each one is mentioned, and finds
postings that match a student's interests. Course project for COMP6885001, Natural Language Processing.

## Setup (Windows, Python 3.12)
```powershell
py -V:3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

## Run the app
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
The trained models in `models/` (about 830 MB) are not meant for Git. Without them the app uses the dictionary extractor.

## Reproduce
| Step | Command (prefix with `.\.venv\Scripts\python.exe`) | Needs |
|---|---|---|
| Build the postings | `scripts\build_postings.py` | Kaggle zip in `data/raw/linkedin/` |
| Train BERT and JobBERT | `scripts\train_ner.py` | GPU, about 40 minutes on an RTX 4050 |
| Score on SkillSpan | `scripts\eval_extraction.py --mode skillspan` | trained models |
| Check train/test overlap | `scripts\analyze_overlap.py` | stored predictions |
| Refresh the app's predictions | `scripts\precompute.py` | trained models |
| Build the relevance pool | `scripts\build_pool.py` | postings, queries |
| Label and judge by hand | see `docs/LABELING.md` | people |
| Score on internships | `scripts\eval_extraction.py --mode internship --annotations data\annotations\spans_a1.json` | labels |
| Score retrieval | `scripts\eval_retrieval.py --annotator a1` | judgments |
| Tests | `-m pytest` | |

Do not rebuild the postings once labeling has started.

## Data and credits
- **SkillSpan** (Zhang et al., NAACL 2022), MIT license, kept in `data/raw/skillspan/LICENSE`. The public release has two
  of the paper's three sources.
- **LinkedIn Job Postings 2023-2024** (arshkon, Kaggle), CC BY-SA 4.0. The postings were scraped from LinkedIn. The 142
  selected ones were cleaned, deduplicated, and had email addresses, phone numbers and links masked.
- **Models:** `bert-base-cased`, `jjzha/jobbert-base-cased`, `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`.

Skill percentages describe this collection only, not the internship market.
