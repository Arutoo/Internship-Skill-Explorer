"""Train dual-head BERT and JobBERT NER models on SkillSpan.

Protocol (strictly zero test-set leakage):
1. Learning-rate sweep on SkillSpan train/dev only (seed=42 across candidate LRs).
   Selects the LR with highest mean dev micro exact F1 across both encoders.
2. Frozen 3-seed training (seeds 42, 43, 44; reusing the identical seed=42 run at
   the selected LR) for each encoder (bert-base-cased, jjzha/jobbert-base-cased).
   Early stopping and best-seed selection use ONLY SkillSpan dev micro exact F1.
3. Saves ONLY the best-dev seed of each encoder (with tokenizer) to models/bert
   and models/jobbert.
4. Writes all run logs to results/extraction_training.json and saves each frozen
   seed's SkillSpan test predictions to results/extraction_seed_preds.json for
   downstream evaluation by scripts/eval_extraction.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from skillexplorer.metrics import span_scores
from skillexplorer.ner import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STRIDE,
    DualHeadTokenClassifier,
    EncodedWindow,
    collate_windows,
    decode_window_predictions,
    encode_sentence_windows,
    save_ner_model,
)
from skillexplorer.paths import MODELS, RESULTS
from skillexplorer.schema import TokenSpan
from skillexplorer.skillspan import Example, load_skillspan

ENCODERS: dict[str, str] = {
    "bert": "bert-base-cased",
    "jobbert": "jjzha/jobbert-base-cased",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_dataset(
    examples: list[Example],
    tokenizer,
    max_length: int,
    stride: int,
    with_labels: bool,
) -> list[EncodedWindow]:
    windows: list[EncodedWindow] = []
    for idx, ex in enumerate(examples):
        windows.extend(
            encode_sentence_windows(
                ex.tokens,
                tokenizer,
                sent_idx=idx,
                max_length=max_length,
                stride=stride,
                tags_skill=ex.tags_skill if with_labels else None,
                tags_knowledge=ex.tags_knowledge if with_labels else None,
            )
        )
    return windows


def make_bucketed_batches(
    windows: list[EncodedWindow],
    batch_size: int,
    rng: random.Random,
    mega_factor: int = 16,
) -> list[list[int]]:
    """Mega-batch length bucketing to minimize padding while preserving SGD randomness."""
    indices = list(range(len(windows)))
    rng.shuffle(indices)
    mega_size = mega_factor * batch_size
    batches: list[list[int]] = []
    for start in range(0, len(indices), mega_size):
        chunk = sorted(indices[start : start + mega_size], key=lambda i: len(windows[i].input_ids))
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j : j + batch_size])
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def predict_windows(
    model: DualHeadTokenClassifier,
    windows: list[EncodedWindow],
    sentence_lengths: list[int],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> list[list[TokenSpan]]:
    model.eval()
    if not windows:
        return [[] for _ in sentence_lengths]

    order = sorted(range(len(windows)), key=lambda i: len(windows[i].input_ids))
    skill_preds: list[list[int]] = [[] for _ in windows]
    knowledge_preds: list[list[int]] = [[] for _ in windows]

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        batch = collate_windows([windows[i] for i in batch_indices], pad_token_id=pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        sk_arg = out["logits_skill"].argmax(dim=-1).cpu().tolist()
        kn_arg = out["logits_knowledge"].argmax(dim=-1).cpu().tolist()
        for orig_idx, sk_row, kn_row in zip(batch_indices, sk_arg, kn_arg):
            skill_preds[orig_idx] = sk_row
            knowledge_preds[orig_idx] = kn_row

    return decode_window_predictions(
        n_sentences=len(sentence_lengths),
        sentence_lengths=sentence_lengths,
        windows=windows,
        skill_preds=skill_preds,
        knowledge_preds=knowledge_preds,
    )


def build_optimizer(
    model: DualHeadTokenClassifier,
    lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_single_run(
    *,
    encoder_key: str,
    backbone_name: str,
    train_windows: list[EncodedWindow],
    dev_windows: list[EncodedWindow],
    dev_lengths: list[int],
    dev_gold: list[list[TokenSpan]],
    pad_token_id: int,
    lr: float,
    seed: int,
    batch_size: int,
    max_epochs: int,
    patience: int,
    device: torch.device,
    phase: str,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one (encoder, lr, seed) run; return best-dev CPU state_dict and run log."""
    set_seed(seed)
    model = DualHeadTokenClassifier.from_pretrained_backbone(backbone_name)
    model.to(device)

    rng = random.Random(seed)
    sample_batches = make_bucketed_batches(train_windows, batch_size, random.Random(seed))
    steps_per_epoch = len(sample_batches)
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = int(0.1 * total_steps)

    optimizer = build_optimizer(model, lr=lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    epoch_logs: list[dict] = []
    run_t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        batches = make_bucketed_batches(train_windows, batch_size, rng)

        total_loss = 0.0
        for batch_idx in batches:
            batch = collate_windows([train_windows[i] for i in batch_idx], pad_token_id=pad_token_id)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_skill = batch["labels_skill"].to(device)
            labels_knowledge = batch["labels_knowledge"].to(device)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels_skill=labels_skill,
                        labels_knowledge=labels_knowledge,
                    )
                    loss = out["loss"]
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels_skill=labels_skill,
                    labels_knowledge=labels_knowledge,
                )
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            total_loss += float(loss.detach().cpu())

        dev_preds = predict_windows(
            model,
            dev_windows,
            dev_lengths,
            pad_token_id=pad_token_id,
            device=device,
            batch_size=64,
        )
        scores = span_scores(dev_gold, dev_preds)
        dev_f1 = float(scores["exact"]["micro"]["f1"])
        dev_sk_f1 = float(scores["exact"]["SKILL"]["f1"])
        dev_kn_f1 = float(scores["exact"]["KNOWLEDGE"]["f1"])
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        avg_loss = total_loss / max(len(batches), 1)

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "dev_f1": round(dev_f1, 6),
                "dev_skill_f1": round(dev_sk_f1, 6),
                "dev_knowledge_f1": round(dev_kn_f1, 6),
                "seconds": ep_sec,
            }
        )
        print(
            f"[{phase}] {encoder_key:7s} lr={lr:.0e} seed={seed} ep={epoch:2d}/{max_epochs} "
            f"loss={avg_loss:.4f} dev_micro_f1={dev_f1:.4f} "
            f"(SK={dev_sk_f1:.4f} KN={dev_kn_f1:.4f}) {ep_sec:.1f}s",
            flush=True,
        )

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"[{phase}] {encoder_key:7s} early stop at ep={epoch} "
                    f"(best ep={best_epoch}, dev_f1={best_dev_f1:.4f})",
                    flush=True,
                )
                break

    total_sec = round(time.perf_counter() - run_t0, 2)
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert best_state is not None
    run_log = {
        "phase": phase,
        "encoder": encoder_key,
        "backbone": backbone_name,
        "lr": lr,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_f1": round(best_dev_f1, 6),
        "seconds": total_sec,
        "epochs": epoch_logs,
    }
    return best_state, run_log


def serialize_spans(preds: list[list[TokenSpan]]) -> list[list[list]]:
    return [[[s.start, s.end, s.label] for s in sent] for sent in preds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BERT and JobBERT NER models on SkillSpan.")
    parser.add_argument("--lr-candidates", type=float, nargs="+", default=[2e-5, 3e-5, 5e-5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--skip-test-preds", action="store_true")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    train_examples = load_skillspan("train")
    dev_examples = load_skillspan("dev")
    dev_gold = [ex.spans for ex in dev_examples]
    dev_lengths = [len(ex.tokens) for ex in dev_examples]

    configs = {}
    tokenizers = {}
    encoded_train = {}
    encoded_dev = {}
    for key, backbone in ENCODERS.items():
        configs[key] = AutoConfig.from_pretrained(backbone)
        tok = AutoTokenizer.from_pretrained(backbone, use_fast=True)
        tokenizers[key] = tok
        encoded_train[key] = encode_dataset(
            train_examples, tok, max_length=args.max_length, stride=args.stride, with_labels=True
        )
        encoded_dev[key] = encode_dataset(
            dev_examples, tok, max_length=args.max_length, stride=args.stride, with_labels=False
        )
        print(
            f"Encoded {key}: train_windows={len(encoded_train[key])}, dev_windows={len(encoded_dev[key])}",
            flush=True,
        )

    total_t0 = time.perf_counter()
    all_runs: list[dict] = []
    sweep_seed = args.seeds[0]

    lr_dev_scores: dict[float, dict[str, float]] = {lr: {} for lr in args.lr_candidates}
    sweep_states: dict[tuple[float, str], tuple[dict[str, torch.Tensor], dict]] = {}

    for lr in args.lr_candidates:
        for key, backbone in ENCODERS.items():
            pad_id = tokenizers[key].pad_token_id or 0
            state, run_log = train_single_run(
                encoder_key=key,
                backbone_name=backbone,
                train_windows=encoded_train[key],
                dev_windows=encoded_dev[key],
                dev_lengths=dev_lengths,
                dev_gold=dev_gold,
                pad_token_id=pad_id,
                lr=lr,
                seed=sweep_seed,
                batch_size=args.batch_size,
                max_epochs=args.epochs,
                patience=args.patience,
                device=device,
                phase="lr_sweep",
            )
            all_runs.append(run_log)
            lr_dev_scores[lr][key] = run_log["best_dev_f1"]
            sweep_states[(lr, key)] = (state, run_log)

    lr_summary = []
    for lr in args.lr_candidates:
        per_enc = lr_dev_scores[lr]
        mean_f1 = float(np.mean(list(per_enc.values())))
        lr_summary.append({"lr": lr, "per_encoder_dev_f1": per_enc, "mean_dev_f1": round(mean_f1, 6)})
    selected_entry = max(lr_summary, key=lambda x: x["mean_dev_f1"])
    selected_lr = float(selected_entry["lr"])
    print(f"\nSelected LR from dev sweep: {selected_lr:.0e} (summary: {lr_summary})\n", flush=True)

    for k in list(sweep_states.keys()):
        if k[0] != selected_lr:
            del sweep_states[k]
    gc.collect()

    test_examples = None if args.skip_test_preds else load_skillspan("test")
    test_lengths = [len(ex.tokens) for ex in test_examples] if test_examples is not None else []
    seed_preds_payload: dict = {
        "selected_lr": selected_lr,
        "seeds": list(args.seeds),
        "encoders": {},
    }

    selected_seeds: dict[str, dict] = {}
    for key, backbone in ENCODERS.items():
        tok = tokenizers[key]
        pad_id = tok.pad_token_id or 0
        test_windows = (
            encode_dataset(
                test_examples, tok, max_length=args.max_length, stride=args.stride, with_labels=False
            )
            if test_examples is not None
            else None
        )

        best_seed_f1 = -1.0
        best_seed_num = -1
        best_seed_state: dict[str, torch.Tensor] | None = None
        best_seed_epoch = 0
        seed_preds_payload["encoders"][key] = {"backbone": backbone, "best_dev_seed": None, "seeds": {}}

        for seed in args.seeds:
            if seed == sweep_seed and (selected_lr, key) in sweep_states:
                state, run_log = sweep_states.pop((selected_lr, key))
                run_log["phase"] = "lr_sweep+final"
                print(
                    f"[final] {key:7s} reusing sweep seed={seed} at selected lr={selected_lr:.0e} "
                    f"(best ep={run_log['best_epoch']}, dev_f1={run_log['best_dev_f1']:.4f})",
                    flush=True,
                )
            else:
                state, run_log = train_single_run(
                    encoder_key=key,
                    backbone_name=backbone,
                    train_windows=encoded_train[key],
                    dev_windows=encoded_dev[key],
                    dev_lengths=dev_lengths,
                    dev_gold=dev_gold,
                    pad_token_id=pad_id,
                    lr=selected_lr,
                    seed=seed,
                    batch_size=args.batch_size,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    device=device,
                    phase="final",
                )
                all_runs.append(run_log)

            if test_windows is not None:
                eval_model = DualHeadTokenClassifier(AutoModel.from_config(configs[key]))
                eval_model.load_state_dict(state)
                eval_model.to(device)
                test_preds = predict_windows(
                    eval_model,
                    test_windows,
                    test_lengths,
                    pad_token_id=pad_id,
                    device=device,
                    batch_size=64,
                )
                seed_preds_payload["encoders"][key]["seeds"][str(seed)] = {
                    "best_dev_f1": run_log["best_dev_f1"],
                    "best_epoch": run_log["best_epoch"],
                    "predictions": serialize_spans(test_preds),
                }
                del eval_model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if run_log["best_dev_f1"] > best_seed_f1:
                best_seed_f1 = run_log["best_dev_f1"]
                best_seed_num = seed
                best_seed_state = state
                best_seed_epoch = run_log["best_epoch"]
            else:
                del state

        assert best_seed_state is not None
        seed_preds_payload["encoders"][key]["best_dev_seed"] = best_seed_num

        save_model = DualHeadTokenClassifier(AutoModel.from_config(configs[key]))
        save_model.load_state_dict(best_seed_state)
        save_dir = MODELS / key
        save_ner_model(
            save_model,
            tok,
            save_dir,
            name=key,
            backbone=backbone,
            max_length=args.max_length,
            stride=args.stride,
            extra_meta={
                "selected_lr": selected_lr,
                "seed": best_seed_num,
                "best_epoch": best_seed_epoch,
                "best_dev_f1": round(best_seed_f1, 6),
            },
        )
        print(
            f"Saved best-dev {key} (seed={best_seed_num}, dev_f1={best_seed_f1:.4f}) -> {save_dir}",
            flush=True,
        )
        selected_seeds[key] = {
            "seed": best_seed_num,
            "best_epoch": best_seed_epoch,
            "best_dev_f1": round(best_seed_f1, 6),
            "model_dir": str(save_dir),
        }
        del save_model, best_seed_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_seconds = round(time.perf_counter() - total_t0, 2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    training_log = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "config": {
            "lr_candidates": args.lr_candidates,
            "sweep_seed": sweep_seed,
            "seeds": args.seeds,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "max_length": args.max_length,
            "stride": args.stride,
            "length_bucketing": True,
            "mixed_precision": "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else ("fp16" if device.type == "cuda" else "none"),
        },
        "lr_sweep_summary": lr_summary,
        "selected_lr": selected_lr,
        "selected_models": selected_seeds,
        "total_training_seconds": total_seconds,
        "runs": all_runs,
    }
    log_path = RESULTS / "extraction_training.json"
    log_path.write_text(json.dumps(training_log, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote training log -> {log_path} (total {total_seconds:.1f}s)", flush=True)

    if test_examples is not None:
        preds_path = RESULTS / "extraction_seed_preds.json"
        preds_path.write_text(json.dumps(seed_preds_payload) + "\n", encoding="utf-8")
        print(f"Wrote frozen-seed test predictions -> {preds_path}", flush=True)


if __name__ == "__main__":
    main()
