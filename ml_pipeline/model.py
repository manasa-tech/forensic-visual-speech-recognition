from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CTC_CHARS: str = " abcdefghijklmnopqrstuvwxyz"
BLANK_IDX: int = 0
VOCAB: List[str] = ["<blank>"] + list(CTC_CHARS)
CHAR_TO_IDX = {ch: idx + 1 for idx, ch in enumerate(CTC_CHARS)}
IDX_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(CTC_CHARS)}


def encode_text_ctc(text: str) -> torch.Tensor:
    cleaned = " ".join(text.lower().strip().split())
    ids = [CHAR_TO_IDX[ch] for ch in cleaned if ch in CHAR_TO_IDX]
    return torch.tensor(ids, dtype=torch.long)


def greedy_ctc_decode(logits_tbc: torch.Tensor) -> List[str]:
    """Decodes logits of shape (T, B, C) into a list of B decoded strings."""
    pred_ids = torch.argmax(logits_tbc, dim=-1).transpose(0, 1)  # (B, T)
    decoded_batch: List[str] = []

    for seq in pred_ids.tolist():
        chars: List[str] = []
        prev = BLANK_IDX
        for idx in seq:
            if idx != BLANK_IDX and idx != prev:
                chars.append(IDX_TO_CHAR.get(idx, ""))
            prev = idx
        decoded_batch.append("".join(chars).strip().upper())

    return decoded_batch


class ForensicVSRModel(nn.Module):
    """3D CNN + 2-Layer BiLSTM + CTC Head for (B, 1, T, 50, 100) mouth ROI sequences."""

    def __init__(
        self,
        num_classes: int = len(VOCAB),
        lstm_hidden: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.cnn3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool3d((None, 4, 8)),
        )

        feat_dim = 64 * 4 * 8
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, lstm_hidden * 2),
            nn.LayerNorm(lstm_hidden * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.bilstm = nn.LSTM(
            input_size=lstm_hidden * 2,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.classifier = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        while x.ndim > 5 and x.shape[0] == 1:
            x = x.squeeze(0)
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, 1, T, 50, 100), got shape {tuple(x.shape)}")

        b, _, t, _, _ = x.shape
        feats = self.cnn3d(x)
        feats = feats.permute(0, 2, 1, 3, 4).contiguous()
        feats = feats.view(b, t, -1)

        seq = self.proj(feats)
        lstm_out, _ = self.bilstm(seq)
        logits = self.classifier(lstm_out)

        log_probs_tbc = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()
        feat_lengths = torch.full((b,), t, dtype=torch.long, device=x.device)
        return log_probs_tbc, feat_lengths
