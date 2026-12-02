"""Dual-head transformer token classifier for SKILL and KNOWLEDGE extraction."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .schema import KNOWLEDGE, SKILL, TokenSpan
from .skillspan import bio_to_spans

TAG2ID: dict[str, int] = {"O": 0, "B": 1, "I": 2}
ID2TAG: tuple[str, str, str] = ("O", "B", "I")
IGNORE_INDEX: int = -100

DEFAULT_MAX_LENGTH: int = 256
DEFAULT_STRIDE: int = 64
META_FILENAME: str = "ner_meta.json"
WEIGHTS_FILENAME: str = "model.safetensors"


@dataclass
class EncodedWindow:
    sent_idx: int
    n_words: int
    win_start: int
    win_end: int
    input_ids: list[int]
    attention_mask: list[int]
    word_positions: list[tuple[int, int]]
    labels_skill: list[int] | None = None
    labels_knowledge: list[int] | None = None


def _tokenize_words(tokens: Sequence[str], tokenizer) -> list[list[int]]:
    """Tokenize each pre-split word into its sub-token IDs without >512 warnings."""
    if not tokens:
        return []
    enc = tokenizer(
        list(tokens),
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return enc["input_ids"]


def _word_margin(word_idx: int, win_start: int, win_end: int, n_words: int) -> float:
    """Distance from ``word_idx`` to the nearest clipped window boundary."""
    left = float("inf") if win_start == 0 else float(word_idx - win_start)
    right = float("inf") if win_end == n_words else float(win_end - 1 - word_idx)
    return min(left, right)


def encode_sentence_windows(
    tokens: Sequence[str],
    tokenizer,
    sent_idx: int = 0,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    tags_skill: Sequence[str] | None = None,
    tags_knowledge: Sequence[str] | None = None,
) -> list[EncodedWindow]:
    """Encode one tokenized sentence into one or more word-aligned windows.

    Every word is covered by at least one window, with ``<= max_length`` sub-tokens
    including ``[CLS]`` and ``[SEP]``. Only the first sub-token of each word carries
    a label; continuation sub-tokens and special tokens receive ``IGNORE_INDEX``.
    When a sentence spans multiple windows, overlapping words have their training
    loss masked outside the window where they have maximum boundary margin so every
    word contributes equally to the loss while keeping full overlap context.
    """
    n_words = len(tokens)
    if n_words == 0:
        return []

    max_content = max_length - 2
    if max_content < 1:
        raise ValueError(f"max_length must be >= 3, got {max_length}")

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must define cls_token_id and sep_token_id")

    raw_subs = _tokenize_words(tokens, tokenizer)
    word_subs = [subs[:max_content] for subs in raw_subs]

    ranges: list[tuple[int, int]] = []
    win_start = 0
    while win_start < n_words:
        cur_len = 0
        win_end = win_start
        while win_end < n_words:
            w_len = len(word_subs[win_end])
            if win_end > win_start and cur_len + w_len > max_content:
                break
            cur_len += w_len
            win_end += 1
        ranges.append((win_start, win_end))
        if win_end >= n_words:
            break

        back_len = 0
        next_start = win_end
        while next_start - 1 > win_start:
            cand_len = len(word_subs[next_start - 1])
            if back_len + cand_len > stride:
                break
            back_len += cand_len
            next_start -= 1
        win_start = next_start if next_start > win_start else win_end

    owner_window: list[int] = [0] * n_words
    if len(ranges) > 1:
        for w in range(n_words):
            best_k = -1
            best_m = -1.0
            for k, (ws, we) in enumerate(ranges):
                if ws <= w < we:
                    m = _word_margin(w, ws, we, n_words)
                    if m > best_m:
                        best_m = m
                        best_k = k
            owner_window[w] = best_k

    has_labels = tags_skill is not None and tags_knowledge is not None
    windows: list[EncodedWindow] = []
    for k, (ws, we) in enumerate(ranges):
        input_ids: list[int] = [cls_id]
        word_positions: list[tuple[int, int]] = []
        lbl_sk: list[int] | None = [IGNORE_INDEX] if has_labels else None
        lbl_kn: list[int] | None = [IGNORE_INDEX] if has_labels else None

        for w in range(ws, we):
            subs = word_subs[w]
            if not subs:
                continue
            first_pos = len(input_ids)
            word_positions.append((w, first_pos))
            input_ids.extend(subs)
            if has_labels:
                assert lbl_sk is not None and lbl_kn is not None
                assert tags_skill is not None and tags_knowledge is not None
                if owner_window[w] == k:
                    lbl_sk.append(TAG2ID[tags_skill[w][0]])
                    lbl_kn.append(TAG2ID[tags_knowledge[w][0]])
                else:
                    lbl_sk.append(IGNORE_INDEX)
                    lbl_kn.append(IGNORE_INDEX)
                if len(subs) > 1:
                    lbl_sk.extend([IGNORE_INDEX] * (len(subs) - 1))
                    lbl_kn.extend([IGNORE_INDEX] * (len(subs) - 1))

        input_ids.append(sep_id)
        if has_labels:
            assert lbl_sk is not None and lbl_kn is not None
            lbl_sk.append(IGNORE_INDEX)
            lbl_kn.append(IGNORE_INDEX)

        windows.append(
            EncodedWindow(
                sent_idx=sent_idx,
                n_words=n_words,
                win_start=ws,
                win_end=we,
                input_ids=input_ids,
                attention_mask=[1] * len(input_ids),
                word_positions=word_positions,
                labels_skill=lbl_sk,
                labels_knowledge=lbl_kn,
            )
        )
    return windows


def decode_window_predictions(
    n_sentences: int,
    sentence_lengths: Sequence[int],
    windows: Sequence[EncodedWindow],
    skill_preds: Sequence[Sequence[int]],
    knowledge_preds: Sequence[Sequence[int]],
) -> list[list[TokenSpan]]:
    """Merge per-window BIO predictions back into one TokenSpan list per sentence.

    When a sentence was split into overlapping windows, each word takes the tag
    from the window where that word has the largest margin to a clipped boundary.
    """
    best_margin: list[list[float]] = [[-1.0] * length for length in sentence_lengths]
    tags_skill: list[list[str]] = [["O"] * length for length in sentence_lengths]
    tags_knowledge: list[list[str]] = [["O"] * length for length in sentence_lengths]

    for win, sk_ids, kn_ids in zip(windows, skill_preds, knowledge_preds):
        s_idx = win.sent_idx
        for word_idx, seq_pos in win.word_positions:
            margin = _word_margin(word_idx, win.win_start, win.win_end, win.n_words)
            if margin > best_margin[s_idx][word_idx]:
                best_margin[s_idx][word_idx] = margin
                tags_skill[s_idx][word_idx] = ID2TAG[int(sk_ids[seq_pos])]
                tags_knowledge[s_idx][word_idx] = ID2TAG[int(kn_ids[seq_pos])]

    out: list[list[TokenSpan]] = []
    for s_idx in range(n_sentences):
        spans = bio_to_spans(tags_skill[s_idx], SKILL) + bio_to_spans(
            tags_knowledge[s_idx], KNOWLEDGE
        )
        out.append(sorted(spans))
    return out


def collate_windows(
    batch: Sequence[EncodedWindow],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of EncodedWindow objects to the longest item in batch."""
    max_len = max(len(w.input_ids) for w in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    has_labels = batch[0].labels_skill is not None
    labels_skill = (
        torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long) if has_labels else None
    )
    labels_knowledge = (
        torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long) if has_labels else None
    )

    for i, w in enumerate(batch):
        length = len(w.input_ids)
        input_ids[i, :length] = torch.tensor(w.input_ids, dtype=torch.long)
        attention_mask[i, :length] = 1
        if has_labels and labels_skill is not None and labels_knowledge is not None:
            assert w.labels_skill is not None and w.labels_knowledge is not None
            labels_skill[i, :length] = torch.tensor(w.labels_skill, dtype=torch.long)
            labels_knowledge[i, :length] = torch.tensor(w.labels_knowledge, dtype=torch.long)

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if labels_skill is not None and labels_knowledge is not None:
        out["labels_skill"] = labels_skill
        out["labels_knowledge"] = labels_knowledge
    return out


class DualHeadTokenClassifier(nn.Module):
    """One shared transformer encoder with separate BIO heads for SKILL and KNOWLEDGE."""

    def __init__(self, encoder: nn.Module, dropout: float | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = encoder.config.hidden_size
        drop = dropout if dropout is not None else getattr(encoder.config, "hidden_dropout_prob", 0.1)
        self.dropout = nn.Dropout(drop)
        self.skill_head = nn.Linear(hidden_size, len(ID2TAG))
        self.knowledge_head = nn.Linear(hidden_size, len(ID2TAG))

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name: str,
        dropout: float | None = None,
    ) -> "DualHeadTokenClassifier":
        encoder = AutoModel.from_pretrained(backbone_name)
        return cls(encoder=encoder, dropout=dropout)

    @classmethod
    def from_local_config(
        cls,
        model_dir: Path,
        dropout: float | None = None,
    ) -> "DualHeadTokenClassifier":
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        encoder = AutoModel.from_config(config)
        return cls(encoder=encoder, dropout=dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels_skill: torch.Tensor | None = None,
        labels_knowledge: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(outputs.last_hidden_state)
        logits_skill = self.skill_head(seq)
        logits_knowledge = self.knowledge_head(seq)
        result: dict[str, torch.Tensor] = {
            "logits_skill": logits_skill,
            "logits_knowledge": logits_knowledge,
        }
        if labels_skill is not None and labels_knowledge is not None:
            flat_sk = labels_skill.view(-1)
            flat_kn = labels_knowledge.view(-1)
            if (flat_sk != IGNORE_INDEX).any():
                loss_skill = F.cross_entropy(
                    logits_skill.view(-1, len(ID2TAG)),
                    flat_sk,
                    ignore_index=IGNORE_INDEX,
                )
            else:
                loss_skill = logits_skill.sum() * 0.0
            if (flat_kn != IGNORE_INDEX).any():
                loss_knowledge = F.cross_entropy(
                    logits_knowledge.view(-1, len(ID2TAG)),
                    flat_kn,
                    ignore_index=IGNORE_INDEX,
                )
            else:
                loss_knowledge = logits_knowledge.sum() * 0.0
            result["loss"] = loss_skill + loss_knowledge
            result["loss_skill"] = loss_skill
            result["loss_knowledge"] = loss_knowledge
        return result


def save_ner_model(
    model: DualHeadTokenClassifier,
    tokenizer,
    save_dir: Path | str,
    *,
    name: str,
    backbone: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    extra_meta: dict | None = None,
) -> None:
    """Save model weights, encoder config, tokenizer, and metadata self-contained."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.encoder.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_safetensors(state, str(out_dir / WEIGHTS_FILENAME))

    meta = {
        "name": name,
        "backbone": backbone,
        "max_length": max_length,
        "stride": stride,
        "dropout": float(model.dropout.p),
        "id2tag": list(ID2TAG),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / META_FILENAME).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


class TransformerExtractor:
    """Offline-loadable dual-head transformer extractor supporting GPU and CPU."""

    def __init__(
        self,
        model_dir: Path | str,
        device: str | None = None,
        name: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / META_FILENAME
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.name: str = name or meta.get("name") or self.model_dir.name
        self.max_length: int = int(meta.get("max_length", DEFAULT_MAX_LENGTH))
        self.stride: int = int(meta.get("stride", DEFAULT_STRIDE))
        self.batch_size: int = batch_size

        if device is None:
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device
        self.device = torch.device(resolved)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
            use_fast=True,
        )
        self.model = DualHeadTokenClassifier.from_local_config(
            self.model_dir,
            dropout=meta.get("dropout"),
        )
        weights_path = self.model_dir / WEIGHTS_FILENAME
        state = load_safetensors(str(weights_path), device="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        if not sentences:
            return []

        windows: list[EncodedWindow] = []
        lengths = [len(s) for s in sentences]
        for idx, tokens in enumerate(sentences):
            windows.extend(
                encode_sentence_windows(
                    tokens,
                    self.tokenizer,
                    sent_idx=idx,
                    max_length=self.max_length,
                    stride=self.stride,
                )
            )

        if not windows:
            return [[] for _ in sentences]

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0

        order = sorted(range(len(windows)), key=lambda i: len(windows[i].input_ids))
        skill_preds: list[list[int]] = [[] for _ in windows]
        knowledge_preds: list[list[int]] = [[] for _ in windows]

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start : start + self.batch_size]
            batch_wins = [windows[i] for i in batch_indices]
            batch = collate_windows(batch_wins, pad_token_id=pad_id)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)

            sk_arg = out["logits_skill"].argmax(dim=-1).cpu().tolist()
            kn_arg = out["logits_knowledge"].argmax(dim=-1).cpu().tolist()
            for orig_idx, sk_row, kn_row in zip(batch_indices, sk_arg, kn_arg):
                skill_preds[orig_idx] = sk_row
                knowledge_preds[orig_idx] = kn_row

        return decode_window_predictions(
            n_sentences=len(sentences),
            sentence_lengths=lengths,
            windows=windows,
            skill_preds=skill_preds,
            knowledge_preds=knowledge_preds,
        )
