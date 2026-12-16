from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml_pipeline.dataset import GridForensicDataset, ctc_collate_fn
from ml_pipeline.model import ForensicVSRModel, encode_text_ctc, greedy_ctc_decode


def _edit_distance(seq_a: List[str], seq_b: List[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[m][n]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(" ".join(reference.upper().split()))
    hyp_chars = list(" ".join(hypothesis.upper().split()))
    if not ref_chars:
        return 0.0
    return round((_edit_distance(ref_chars, hyp_chars) / len(ref_chars)) * 100.0, 2)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.upper().split()
    hyp_words = hypothesis.upper().split()
    if not ref_words:
        return 0.0
    return round((_edit_distance(ref_words, hyp_words) / len(ref_words)) * 100.0, 2)


def apply_forensic_degradation(
    x_1tchw: torch.Tensor,
    blur_radius: float = 0.0,
    res_width: int = 100,
    fps: int = 25,
    contrast_pct: int = 100,
) -> torch.Tensor:
    """Applies blur, width downsampling, FPS subsampling, and contrast scaling to (1, T, 50, 100)."""
    x = x_1tchw.clone().float()

    factor = max(0.2, contrast_pct / 100.0)
    if contrast_pct != 100:
        x = torch.clamp((x - 0.5) * factor + 0.5, 0.0, 1.0)

    low_w = max(16, min(100, int(res_width)))
    low_h = max(8, int(round(50 * (low_w / 100.0))))
    if low_w < 100:
        small = F.interpolate(x, size=(low_h, low_w), mode="bilinear", align_corners=False)
        x = F.interpolate(small, size=(50, 100), mode="bilinear", align_corners=False)

    if 0 < fps < 25:
        step = max(1, int(round(25 / fps)))
        x = x[:, ::step, :, :]
        if x.shape[1] == 0:
            x = x_1tchw[:, :1, :, :].clone().float()

    if blur_radius > 0.0:
        k = int(round(blur_radius)) * 2 + 1
        k = max(3, min(15, k if k % 2 == 1 else k + 1))
        pad = k // 2
        x_4d = x.squeeze(0).unsqueeze(1)  # (T, 1, 50, 100)
        passes = max(1, int(round(blur_radius / 2.5)))
        for _ in range(passes):
            x_4d = F.avg_pool2d(F.pad(x_4d, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
        x = x_4d.squeeze(1).unsqueeze(0)

    return torch.clamp(x, 0.0, 1.0)


def run_stress_suite(model: nn.Module, base_x_1tchw: torch.Tensor, reference: str) -> List[Dict]:
    scenarios = [
        {"name": "clean_25fps", "blur": 0.0, "width": 100, "fps": 25, "contrast": 100},
        {"name": "cctv_blur_4.5px", "blur": 4.5, "width": 100, "fps": 25, "contrast": 100},
        {"name": "lowres_36px_12fps", "blur": 2.0, "width": 36, "fps": 12, "contrast": 100},
        {"name": "heavy_cctv_stress", "blur": 7.5, "width": 28, "fps": 8, "contrast": 65},
    ]

    model.eval()
    results: List[Dict] = []
    with torch.no_grad():
        for sc in scenarios:
            deg_x = apply_forensic_degradation(
                base_x_1tchw,
                blur_radius=sc["blur"],
                res_width=sc["width"],
                fps=sc["fps"],
                contrast_pct=sc["contrast"],
            )
            batch_x = deg_x.unsqueeze(0)  # (1, 1, T, 50, 100)
            log_probs_tbc, _ = model(batch_x)
            hyp = greedy_ctc_decode(log_probs_tbc)[0]
            results.append(
                {
                    "scenario": sc["name"],
                    "transcript": hyp,
                    "reference": reference,
                    "cer": compute_cer(reference, hyp),
                    "wer": compute_wer(reference, hyp),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & stress-evaluate ForensicVSRModel on GRID")
    parser.add_argument("--data-root", type=str, default="data/grid")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    reports_dir = out_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = GridForensicDataset(data_root=args.data_root, exclude_speakers=("s21",))
    model = ForensicVSRModel()
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if len(dataset) > 0:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=ctc_collate_fn)
        model.train()
        for epoch in range(1, args.epochs + 1):
            total_loss = 0.0
            for batch_x, flat_targets, in_lens, tgt_lens, _ in loader:
                optimizer.zero_grad()
                log_probs_tbc, feat_lens = model(batch_x)
                loss = ctc_loss_fn(log_probs_tbc, flat_targets, feat_lens, tgt_lens)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            print(f"Epoch {epoch}/{args.epochs} | CTC Loss: {total_loss / max(1, len(loader)):.4f}")

        sample_x, _, _, _, sample_ref = dataset[0]
        base_x = sample_x
        reference = sample_ref
    else:
        print(f"No GRID video files found under '{args.data_root}' (s21 excluded). Running dry-run tensor pass.")
        base_x = torch.rand((1, 30, 50, 100), dtype=torch.float32)
        reference = "PLACE GREEN AT J TWO PLEASE"
        sample_target = encode_text_ctc(reference)
        for epoch in range(1, args.epochs + 1):
            optimizer.zero_grad()
            log_probs_tbc, feat_lens = model(base_x.unsqueeze(0))
            tgt_lens = torch.tensor([sample_target.numel()], dtype=torch.long)
            loss = ctc_loss_fn(log_probs_tbc, sample_target, feat_lens, tgt_lens)
            loss.backward()
            optimizer.step()
            print(f"Dry-run epoch {epoch}/{args.epochs} | CTC Loss: {float(loss.item()):.4f}")

    checkpoint_path = out_dir / "forensic_vsr_ctc.pt"
    torch.save(model.state_dict(), checkpoint_path)

    stress_results = run_stress_suite(model, base_x, reference)
    report_path = reports_dir / "stress_eval.json"
    report_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "excluded_speakers": ["s21"],
                "results": stress_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint to {checkpoint_path} and report to {report_path}")


if __name__ == "__main__":
    main()
