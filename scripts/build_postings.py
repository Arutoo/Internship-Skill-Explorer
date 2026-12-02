"""Build data/processed/postings.jsonl: tech/data internships from the Kaggle LinkedIn dataset.

Selection, cleaning, near-duplicate removal and the dev/test split are all deterministic.
"""
import csv
import io
import json
import random
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

from sklearn.feature_extraction.text import TfidfVectorizer

from skillexplorer.paths import LINKEDIN_ZIP, POSTINGS, PROCESSED
from skillexplorer.schema import save_postings
from skillexplorer.textprep import make_posting

SEED, N_TEST, DUP_SIM, MIN_WORDS = 13, 25, 0.85, 60
csv.field_size_limit(2**31 - 1)

INTERN = re.compile(r"\bintern(ship)?s?\b|\bco-?op\b", re.I)
DATA = re.compile(
    r"\bdata\b|machine learning|\bMLE?\b|\bAI\b|artificial intelligence|\bNLP\b|computer vision|"
    r"business intelligence|business analytics|^analytics|- analytics|analytics intern", re.I)
SOFTWARE = re.compile(
    r"software|python|\bdeveloper\b|front.?end|back.?end|full.?stack|android|\biOS\b|devops|computer science|"
    r"application development|\bcloud\b|\bweb dev|cyber ?security|security engineer|information security|"
    r"\bSOC analyst|IT security|embedded security|\bIT intern|information technology|IT applic", re.I)
EXCLUDE = re.compile(
    r"photography|data center|data maintenance|marketing|master data|librarian|audit|underwriting|"
    r"customer support|business development|hardware|electrical|graph designer|instrumentation|"
    r"product manager|technical support|drug design", re.I)


def category(title: str) -> str | None:
    if not INTERN.search(title) or EXCLUDE.search(title):
        return None
    return "data" if DATA.search(title) else "software" if SOFTWARE.search(title) else None


def main() -> None:
    cands = []
    with zipfile.ZipFile(LINKEDIN_ZIP) as z, z.open("postings.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace")):
            cat = category(r["title"])
            if not cat:
                continue
            ts = r["original_listed_time"] or r["listed_time"]
            date = datetime.fromtimestamp(float(ts) / 1000, timezone.utc).date().isoformat() if ts else ""
            p = make_posting(r["job_id"], r["title"], r["description"], company=r["company_name"],
                             location=r["location"], category=cat,
                             source="Kaggle arshkon/linkedin-job-postings (CC BY-SA 4.0)",
                             source_url=r["job_posting_url"], listed_date=date)
            if len(p.text.split()) >= MIN_WORDS:
                cands.append(p)

    cands.sort(key=lambda p: (-len(p.text), p.id))
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(p.text for p in cands)
    sim = (X @ X.T).toarray()
    keep: list[int] = []
    for i in range(len(cands)):
        if all(sim[i, j] < DUP_SIM for j in keep):
            keep.append(i)
    posts = [cands[i] for i in keep]

    by_company = defaultdict(list)
    for p in posts:
        by_company[p.company or p.id].append(p)
    groups = [by_company[k] for k in sorted(by_company)]
    random.Random(SEED).shuffle(groups)
    n_data = round(N_TEST * sum(p.category == "data" for p in posts) / len(posts))
    need = {"data": n_data, "software": N_TEST - n_data}
    for g in groups:
        c = {k: sum(p.category == k for p in g) for k in need}
        if len(g) <= 2 and all(c[k] <= need[k] for k in need):
            for p in g:
                p.split = "test"
            for k in need:
                need[k] -= c[k]
    posts.sort(key=lambda p: p.id)
    save_postings(POSTINGS, posts)

    stats = {"candidates": len(cands), "after_dedup": len(posts), "seed": SEED, "dup_similarity": DUP_SIM}
    for s in ("dev", "test"):
        q = [p for p in posts if p.split == s]
        stats[s] = {"postings": len(q), "data": sum(p.category == "data" for p in q),
                    "software": sum(p.category == "software" for p in q), "companies": len({p.company for p in q}),
                    "sentences": sum(len(p.sentences) for p in q), "words": sum(len(p.text.split()) for p in q)}
    (PROCESSED / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
