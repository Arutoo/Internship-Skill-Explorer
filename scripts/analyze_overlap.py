"""How much do SkillSpan test sentences that also occur in train inflate the scores?

The official splits share sentences (mostly company boilerplate). This re-scores the stored per-seed test
predictions on the test sentences whose exact tokens never occur in train, and writes
results/extraction_overlap.json. It is an analysis only; no model choice depends on it.
"""
import json
import statistics

from skillexplorer.extractors import load_extractor
from skillexplorer.metrics import span_scores
from skillexplorer.paths import RESULTS
from skillexplorer.schema import TokenSpan
from skillexplorer.skillspan import load_skillspan


def key(e) -> str:
    return " ".join(e.tokens).lower()


def main() -> None:
    train = {key(e) for e in load_skillspan("train")}
    test = load_skillspan("test")
    seen = [i for i, e in enumerate(test) if key(e) in train]
    unseen = [i for i, e in enumerate(test) if key(e) not in train]
    subsets = {"all": list(range(len(test))), "unseen_in_train": unseen, "seen_in_train": seen}

    raw = json.loads((RESULTS / "extraction_seed_preds.json").read_text(encoding="utf-8"))
    runs: dict[str, list] = {"dictionary": [load_extractor("dictionary").predict([e.tokens for e in test])]}
    for name in ("bert", "jobbert"):
        runs[name] = [[[TokenSpan(*s) for s in sent] for sent in r["predictions"]]
                      for r in raw["encoders"][name]["seeds"].values()]

    out = {
        "n_test": len(test), "n_seen_in_train": len(seen),
        "gold_spans": {k: sum(len(test[i].spans) for i in idx) for k, idx in subsets.items()},
        "exact_micro_f1": {},
    }
    for name, seeds in runs.items():
        out["exact_micro_f1"][name] = {}
        for sub, idx in subsets.items():
            f = [span_scores([test[i].spans for i in idx], [p[i] for i in idx])["exact"]["micro"]["f1"] for p in seeds]
            out["exact_micro_f1"][name][sub] = {"mean": statistics.mean(f), "n_seeds": len(f),
                                                "std": statistics.stdev(f) if len(f) > 1 else None}
    (RESULTS / "extraction_overlap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
