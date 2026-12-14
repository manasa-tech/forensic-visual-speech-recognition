from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml_pipeline.dataset import GridForensicDataset, ctc_collate_fn
from ml_pipeline.model import BLANK_IDX, ForensicVSRModel, greedy_ctc_decode


def edit_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """Levenshtein edit distance between two word or character sequences."""
    n, m = len(seq_a), len(seq_b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(reference.strip().upper())
    hyp_chars = list(hypothesis.strip().upper())
    if not ref_chars:
        return 0.0 if not hyp_chars else 100.0
    return round((edit_distance(ref_chars, hyp_chars) / len(ref_chars)) * 100.0, 2)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.strip().upper().split()
    hyp_words = hypothesis.strip().upper().split()
    if not ref_words:
        return 0.0 if not hyp_words else 100.0
    return round((edit_distance(ref_words, hyp_words) / len(ref_words)) * 100.0, 2)


def apply_forensic_degradation(
    tensor_1tchw: torch.Tensor,
    blur_radius: float = 0.0,
    res_width: int = 100,
    fps: int = 25,
    contrast_pct: int = 100,
) -> torch.Tensor:
    """
    Applies forensic degradations to a (1, T, 50, 100) float tensor in [0.0, 1.0].
    """
    arr = tensor_1tchw.squeeze(0).detach().cpu().numpy()  # (T, 50, 100)
    t_len = arr.shape[0]

    # Temporal FPS subsampling (assuming 25 FPS nominal)
    if 0 < fps < 25 and t_len > 1:
        step = max(1, int(round(25.0 / fps)))
        indices = list(range(0, t_len, step)) or [0]
        arr = arr[indices]

    out_frames: List[np.ndarray] = []
    contrast_factor = max(0.2, contrast_pct / 100.0)
    low_w = max(16, min(100, int(res_width)))
    low_h = max(8, int(round(50 * (low_w / 100.0))))

    for frame in arr:
        f = np.clip(frame, 0.0, 1.0)
        if contrast_pct != 100:
            f = np.clip((f - 0.5) * contrast_factor + 0.5, 0.0, 1.0)

        u8 = (f * 255.0).astype(np.uint8)

        if low_w < 100:
            small = cv2.resize(u8, (low_w, low_h), interpolation=cv2.INTER_LINEAR)
            u8 = cv2.resize(small, (100, 50), interpolation=cv2.INTER_LINEAR)

        if blur_radius > 0.0:
            ksize = max(3, int(round(blur_radius * 2)) | 1)
            u8 = cv2.GaussianBlur(u8, (ksize, ksize), sigmaX=blur_radius)

        out_frames.append(u8.astype(np.float32) / 255.0)

    stacked = np.stack(out_frames, axis=0)  # (T', 50, 100)
    return torch.from_numpy(stacked).unsqueeze(0).to(tensor_1tchw.device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CTCLoss,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0

    for batch_x, flat_targets, in_lens, tgt_lens, _ in loader:
        batch_x = batch_x.to(device)
        flat_targets = flat_targets.to(device)
        in_lens = in_lens.to(device)
        tgt_lens = tgt_lens.to(device)

        optimizer.zero_grad()
        log_probs_tbc, feat_lens = model(batch_x)
        effective_in_lens = torch.minimum(feat_lens, in_lens)

        loss = criterion(log_probs_tbc, flat_targets, effective_in_lens, tgt_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.item())
        steps += 1

    return round(total_loss / max(1, steps), 4)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    blur_radius: float = 0.0,
    res_width: int = 100,
    fps: int = 25,
    contrast_pct: int = 100,
) -> Dict[str, float]:
    model.eval()
    cers: List[float] = []
    wers: List[float] = []

    for batch_x, _, _, _, transcripts in loader:
        degraded_list = [
            apply_forensic_degradation(
                batch_x[i],
                blur_radius=blur_radius,
                res_width=res_width,
                fps=fps,
                contrast_pct=contrast_pct,
            )
            for i in range(batch_x.shape[0])
        ]
        max_t = max(item.shape[1] for item in degraded_list)
        padded = [
            torch.cat([item, torch.zeros((1, max_t - item.shape[1], 50, 100))], dim=1)
            if item.shape[1] < max_t
            else item
            for item in degraded_list
        ]
        x_in = torch.stack(padded, dim=0).to(device)

        log_probs_tbc, _ = model(x_in)
        preds = greedy_ctc_decode(log_probs_tbc)

        for ref, hyp in zip(transcripts, preds):
            cers.append(compute_cer(ref, hyp))
            wers.append(compute_wer(ref, hyp))

    return {
        "cer_pct": round(float(np.mean(cers)) if cers else 0.0, 2),
        "wer_pct": round(float(np.mean(wers)) if wers else 0.0, 2),
        "samples": len(cers),
    }


def run_stress_suite(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_json: Path = Path("outputs/reports/stress_eval.json"),
) -> List[Dict]:
    scenarios = [
        {"name": "Clean Nominal", "blur": 0.0, "width": 100, "fps": 25, "contrast": 100},
        {"name": "Gaussian Blur (6px)", "blur": 6.0, "width": 100, "fps": 25, "contrast": 100},
        {"name": "Low Res (36px)", "blur": 0.0, "width": 36, "fps": 25, "contrast": 100},
        {"name": "Low FPS (10 FPS)", "blur": 0.0, "width": 100, "fps": 10, "contrast": 100},
        {"name": "Low Contrast (55%)", "blur": 0.0, "width": 100, "fps": 25, "contrast": 55},
        {"name": "Compound CCTV", "blur": 4.0, "width": 48, "fps": 12, "contrast": 65},
    ]

    results: List[Dict] = []
    for cfg in scenarios:
        metrics = evaluate_dataset(
            model=model,
            loader=loader,
            device=device,
            blur_radius=cfg["blur"],
            res_width=cfg["width"],
            fps=cfg["fps"],
            contrast_pct=cfg["contrast"],
        )
        results.append({**cfg, **metrics})

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic VSR Training & Stress Evaluation")
    parser.add_argument("--data-root", type=str, default="data/grid")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=str, default="outputs/forensic_vsr_ctc.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ForensicVSRModel().to(device)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_ds = GridForensicDataset(data_root=args.data_root, exclude_speakers=("s21",))
    val_s21_ds = GridForensicDataset(
        data_root=args.data_root,
        exclude_speakers=(),
        include_speakers=("s21",),
    )

    if len(train_ds) > 0:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=ctc_collate_fn)
        for epoch in range(1, args.epochs + 1):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            print(f"Epoch {epoch}/{args.epochs} · CTC Loss: {loss}")

        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
        print(f"Saved checkpoint to {args.checkpoint}")
    else:
        print(f"No GRID clips found under '{args.data_root}' (excluding s21); running dry-run stress suite.")
        dummy_x = torch.rand(2, 1, 20, 50, 100)
        dummy_batch = [(dummy_x, torch.tensor([1, 2, 3]), 20, 3, "PLACE GREEN AT J TWO PLEASE")]
        dry_loader = DataLoader(dummy_batch, batch_size=2, collate_fn=ctc_collate_fn)
        stress = run_stress_suite(model, dry_loader, device)
        print(json.dumps(stress, indent=2))
        return

    if len(val_s21_ds) > 0:
        val_loader = DataLoader(val_s21_ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate_fn)
        stress = run_stress_suite(model, val_loader, device)
        print("Unseen Speaker s21 Stress Results:")
        print(json.dumps(stress, indent=2))


if __name__ == "__main__":
    main()
