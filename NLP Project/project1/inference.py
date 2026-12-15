"""Pure-PyTorch inference module for the fine-tuned DistilBERT emotion model."""

from __future__ import annotations

import json
import math
import struct
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}


def load_safetensors_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    """Load tensors from a .safetensors file without external dependencies."""
    raw = path.read_bytes()
    header_size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_size].decode("utf-8"))
    header.pop("__metadata__", None)

    data_start = 8 + header_size
    buf = memoryview(raw)
    state_dict: Dict[str, torch.Tensor] = {}

    for name, info in header.items():
        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        tensor = torch.frombuffer(
            bytearray(buf[data_start + start : data_start + end]),
            dtype=dtype,
        ).reshape(info["shape"])
        state_dict[name] = tensor

    return state_dict


def _is_whitespace(ch: str) -> bool:
    return ch in (" ", "\t", "\n", "\r") or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch) in ("Cc", "Cf")


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


class WordPieceTokenizer:
    """BertTokenizer-compatible WordPiece tokenizer loaded from tokenizer.json."""

    def __init__(self, tokenizer_json_path: Path, tokenizer_config_path: Path) -> None:
        tok_data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        tok_cfg = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))

        model_section = tok_data["model"]
        normalizer = tok_data.get("normalizer") or {}

        self.vocab: Dict[str, int] = model_section["vocab"]
        self.unk_token: str = model_section.get("unk_token", "[UNK]")
        self.subword_prefix: str = model_section.get("continuing_subword_prefix", "##")
        self.max_input_chars_per_word: int = model_section.get("max_input_chars_per_word", 100)

        self.cls_token: str = tok_cfg.get("cls_token", "[CLS]")
        self.sep_token: str = tok_cfg.get("sep_token", "[SEP]")
        self.pad_token: str = tok_cfg.get("pad_token", "[PAD]")
        self.max_length: int = int(tok_cfg.get("model_max_length", 512))

        self.lowercase: bool = bool(normalizer.get("lowercase", tok_cfg.get("do_lower_case", True)))
        strip_accents = normalizer.get("strip_accents", tok_cfg.get("strip_accents"))
        # HuggingFace BertNormalizer strips accents automatically when lowercase=True and strip_accents is None.
        self.strip_accents: bool = self.lowercase if strip_accents is None else bool(strip_accents)
        self.handle_chinese_chars: bool = bool(normalizer.get("handle_chinese_chars", True))

        self.cls_id = self.vocab[self.cls_token]
        self.sep_id = self.vocab[self.sep_token]
        self.unk_id = self.vocab[self.unk_token]

    def _normalize(self, text: str) -> str:
        cleaned: List[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                cleaned.append(" ")
            elif self.handle_chinese_chars and _is_chinese_char(cp):
                cleaned.append(f" {ch} ")
            else:
                cleaned.append(ch)
        out = "".join(cleaned)

        if self.lowercase:
            out = out.lower()
        if self.strip_accents:
            out = "".join(
                ch for ch in unicodedata.normalize("NFD", out) if unicodedata.category(ch) != "Mn"
            )
        return out

    def _pre_tokenize(self, text: str) -> List[str]:
        tokens: List[str] = []
        for raw_word in text.strip().split():
            current: List[str] = []
            for ch in raw_word:
                if _is_punctuation(ch):
                    if current:
                        tokens.append("".join(current))
                        current = []
                    tokens.append(ch)
                else:
                    current.append(ch)
            if current:
                tokens.append("".join(current))
        return tokens

    def _wordpiece(self, word: str) -> List[int]:
        if len(word) > self.max_input_chars_per_word:
            return [self.unk_id]

        sub_ids: List[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            matched_id = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = self.subword_prefix + piece
                if piece in self.vocab:
                    matched_id = self.vocab[piece]
                    break
                end -= 1
            if matched_id is None:
                return [self.unk_id]
            sub_ids.append(matched_id)
            start = end
        return sub_ids

    def encode(self, text: str) -> List[int]:
        normalized = self._normalize(text)
        pre_tokens = self._pre_tokenize(normalized)

        word_ids: List[int] = []
        for word in pre_tokens:
            word_ids.extend(self._wordpiece(word))

        max_body = self.max_length - 2
        if len(word_ids) > max_body:
            word_ids = word_ids[:max_body]

        return [self.cls_id, *word_ids, self.sep_id]


class DistilBertEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, max_position_embeddings: int, dim: int) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, dim)
        self.position_embeddings = nn.Embedding(max_position_embeddings, dim)
        self.LayerNorm = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        x = self.word_embeddings(input_ids) + self.position_embeddings(pos_ids)
        return self.LayerNorm(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_lin = nn.Linear(dim, dim)
        self.k_lin = nn.Linear(dim, dim)
        self.v_lin = nn.Linear(dim, dim)
        self.out_lin = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_lin(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_lin(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_lin(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q / math.sqrt(self.head_dim), k.transpose(-2, -1))
        mask = attention_mask[:, None, None, :].to(torch.bool)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_lin(context)


class FFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.attention = MultiHeadSelfAttention(dim, n_heads)
        self.sa_layer_norm = nn.LayerNorm(dim, eps=1e-12)
        self.ffn = FFN(dim, hidden_dim)
        self.output_layer_norm = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        sa_out = self.sa_layer_norm(x + self.attention(x, attention_mask))
        return self.output_layer_norm(sa_out + self.ffn(sa_out))


class Transformer(nn.Module):
    def __init__(self, n_layers: int, dim: int, n_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [TransformerBlock(dim, n_heads, hidden_dim) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        for block in self.layer:
            x = block(x, attention_mask)
        return x


class DistilBertModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.embeddings = DistilBertEmbeddings(
            vocab_size=cfg["vocab_size"],
            max_position_embeddings=cfg["max_position_embeddings"],
            dim=cfg["dim"],
        )
        self.transformer = Transformer(
            n_layers=cfg["n_layers"],
            dim=cfg["dim"],
            n_heads=cfg["n_heads"],
            hidden_dim=cfg["hidden_dim"],
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.embeddings(input_ids)
        return self.transformer(hidden, attention_mask)


class DistilBertForSequenceClassification(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        num_labels = len(cfg["id2label"])
        self.distilbert = DistilBertModel(cfg)
        self.pre_classifier = nn.Linear(cfg["dim"], cfg["dim"])
        self.classifier = nn.Linear(cfg["dim"], num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.distilbert(input_ids, attention_mask)
        cls_repr = hidden[:, 0]
        pooled = F.relu(self.pre_classifier(cls_repr))
        return self.classifier(pooled)


@dataclass
class EmotionPrediction:
    top_label: str
    confidence: float
    scores: List[Dict[str, float | str]]
    token_count: int
    latency_ms: float


class EmotionClassifier:
    """Loads the saved DistilBERT model and runs emotion predictions."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.id2label: Dict[int, str] = {
            int(k): v for k, v in self.config["id2label"].items()
        }

        self.tokenizer = WordPieceTokenizer(
            self.model_dir / "tokenizer.json",
            self.model_dir / "tokenizer_config.json",
        )
        self.model = DistilBertForSequenceClassification(self.config)
        state_dict = load_safetensors_state_dict(self.model_dir / "model.safetensors")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> EmotionPrediction:
        start = time.perf_counter()
        token_ids = self.tokenizer.encode(text)
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        logits = self.model(input_ids, attention_mask)
        probs = F.softmax(logits[0], dim=-1).tolist()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        scores = sorted(
            (
                {"label": self.id2label[idx], "score": float(prob)}
                for idx, prob in enumerate(probs)
            ),
            key=lambda item: float(item["score"]),
            reverse=True,
        )

        return EmotionPrediction(
            top_label=str(scores[0]["label"]),
            confidence=float(scores[0]["score"]),
            scores=scores,
            token_count=len(token_ids),
            latency_ms=round(elapsed_ms, 2),
        )
