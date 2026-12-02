from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SKILLSPAN = DATA / "raw" / "skillspan"
LINKEDIN_ZIP = DATA / "raw" / "linkedin" / "linkedin-job-postings.zip"
PROCESSED = DATA / "processed"
POSTINGS = PROCESSED / "postings.jsonl"
ANNOTATIONS = DATA / "annotations"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
