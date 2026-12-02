# Design and interface contract

Course project (NLP, COMP6885001), solo. An app that extracts skills from English tech/data internship
postings, shows how often they occur, and retrieves postings matching a student's interest.

**Research questions**
1. How much does skill extraction degrade from general job ads (SkillSpan) to internship postings?
2. Does domain-adapted JobBERT beat plain BERT on either, and how far ahead of a dictionary are both?
3. Does Sentence-BERT retrieval beat TF-IDF on precision at 5?

**Targets (hypotheses):** internship exact-span micro-F1 around 0.55, above the dictionary baseline;
mean P@5 of at least 0.70 and above TF-IDF. Published SkillSpan test F1 is about 0.58 (BERT-base) and 0.60 (JobBERT).

## Ground rules
- **Human labels come only from humans.** No code may write gold spans or relevance judgments into
  `data/annotations/`. Tests use synthetic fixtures in `tmp_path`.
- Held-out data: the SkillSpan `test` split and postings with `split == "test"`. Do not read them to design
  rules, dictionary entries, aliases, thresholds or hyperparameters. Only final evaluation scripts touch them.
- Never invent a number. Every reported figure comes from a script that wrote it to `results/`.
- Environment: `.venv/Scripts/python` (Python 3.12, Windows). RTX 4050, 6 GB VRAM.
- Shared modules (`schema.py`, `textprep.py`, `skillspan.py`, `paths.py`) are fixed. Report problems instead of editing.
- All file I/O uses `encoding="utf-8"`.

## Data
- `data/raw/skillspan/{train,dev,test}.json`: loaded by `skillspan.load_skillspan(split)`.
- `data/processed/postings.jsonl`: loaded by `schema.load_postings(POSTINGS, split=None)`.
  Char offsets refer to `Posting.text`. Statistics are in `data/processed/stats.json`.

## Modules

### Extraction
| File | Provides |
|---|---|
| `src/skillexplorer/metrics.py` | `span_scores(gold, pred) -> dict` |
| `src/skillexplorer/dictionary.py` | `DictionaryExtractor` (spaCy `PhraseMatcher`) |
| `data/dictionary/skills.csv` | `term,label` |
| `src/skillexplorer/ner.py` | `TransformerExtractor(model_dir, device=None)`: one encoder, two BIO heads |
| `src/skillexplorer/extractors.py` | `available_extractors() -> list[str]`, `load_extractor(name) -> Extractor`; names `dictionary`, `bert`, `jobbert` |
| `scripts/train_ner.py`, `scripts/eval_extraction.py` | training; evaluation into `results/` |

### Retrieval and labeling
| File | Provides |
|---|---|
| `src/skillexplorer/retrieval.py` | `Hit(posting_id, score, start, end)` (best passage as char offsets into `Posting.text`), `TfidfDocRetriever`, `TfidfPassageRetriever`, `SbertRetriever`, each `(postings)` then `.search(query, k=5) -> list[Hit]`; `load_retriever(name, postings)` with names `tfidf_doc`, `tfidf_passage`, `sbert` |
| `data/queries.json` | `[{"id": "q01", "split": "dev" or "test", "text": "..."}]` |
| `scripts/build_pool.py`, `scripts/eval_retrieval.py` | pooled top-5 for judging; P@5 |
| `tools/label_server.py` | local annotation and relevance-judging UI |

### Application
| File | Provides |
|---|---|
| `src/skillexplorer/normalize.py` | `canonical(surface: str, label: str) -> str` |
| `data/dictionary/aliases.csv` | `alias,canonical` |
| `src/skillexplorer/aggregate.py` | skill frequencies (once per posting) and skill gap |
| `src/skillexplorer/ingest.py` | uploaded CSV to `list[Posting]` with `split="user"` |
| `app/streamlit_app.py` | the demo |

## Label file formats
`data/annotations/spans_<annotator>.json`
```json
{"annotator": "a1", "guideline_version": 2,
 "postings": {"<posting_id>": {"done": true, "text_sha1": "<sha1 of Posting.text utf-8>",
   "spans": [{"start": 10, "end": 16, "label": "KNOWLEDGE"}]}}}
```
`data/annotations/relevance_pool.json`: `{"q01": ["<posting_id>", "..."]}`, shuffled, with no system names.

`data/annotations/relevance_<annotator>.json`: `{"q01": {"<posting_id>": 1}}` where 1 is relevant and 0 is not.
