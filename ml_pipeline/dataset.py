from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ml_pipeline.model import encode_text_ctc
from ml_pipeline.roi_extractor import extract_video_mouth_tensor


def parse_grid_align_file(align_path: Path) -> str:
    """Parses a GRID .align file into a clean uppercase space-separated transcript."""
    words: List[str] = []
    for line in align_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 3:
            token = parts[2].lower()
            if token not in {"sil", "sp"}:
                words.append(token.upper())
    return " ".join(words)


@dataclass
class GridSample:
    video_path: Path
    speaker_id: str
    transcript: str
    align_path: Optional[Path] = None


class GridForensicDataset(Dataset):
    """GRID corpus dataset excluding speaker 's21' by default for unseen-speaker evaluation."""

    def __init__(
        self,
        data_root: str | Path,
        exclude_speakers: Sequence[str] = ("s21",),
        include_speakers: Optional[Sequence[str]] = None,
        target_fps: Optional[int] = 25,
    ) -> None:
        self.root = Path(data_root)
        self.excluded = {s.lower() for s in exclude_speakers}
        self.included = {s.lower() for s in include_speakers} if include_speakers else None
        self.target_fps = target_fps
        self.samples: List[GridSample] = self._discover_samples()

    def _discover_samples(self) -> List[GridSample]:
        if not self.root.exists():
            return []

        found: List[GridSample] = []
        for vid_path in sorted(self.root.rglob("*")):
            if vid_path.suffix.lower() not in {".mpg", ".mp4", ".avi", ".mov"}:
                continue

            speaker = next(
                (part.lower() for part in vid_path.parts if part.lower().startswith("s") and part[1:].isdigit()),
                "unknown",
            )

            if speaker in self.excluded:
                continue
            if self.included is not None and speaker not in self.included:
                continue

            align_candidate = vid_path.with_suffix(".align")
            transcript = parse_grid_align_file(align_candidate) if align_candidate.exists() else "BIN BLUE AT A TWO NOW"

            found.append(
                GridSample(
                    video_path=vid_path,
                    speaker_id=speaker,
                    transcript=transcript,
                    align_path=align_candidate if align_candidate.exists() else None,
                )
            )
        return found

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, int, str]:
        sample = self.samples[idx]
        tensor_1tchw, _ = extract_video_mouth_tensor(sample.video_path, target_fps=self.target_fps)
        x = torch.from_numpy(tensor_1tchw).float()
        while x.ndim > 4 and x.shape[0] == 1:
            x = x.squeeze(0)
        if x.ndim == 3:
            x = x.unsqueeze(0)  # (1, T, 50, 100)
        target = encode_text_ctc(sample.transcript)
        input_len = x.shape[1]
        target_len = target.numel()
        return x, target, input_len, target_len, sample.transcript


def ctc_collate_fn(batch):
    xs, targets, in_lens, tgt_lens, transcripts = zip(*batch)
    norm_xs = []
    for x in xs:
        while x.ndim > 4 and x.shape[0] == 1:
            x = x.squeeze(0)
        if x.ndim == 3:
            x = x.unsqueeze(0)  # (1, T, 50, 100)
        norm_xs.append(x)

    max_t = max(x.shape[1] for x in norm_xs)
    padded_xs = [
        torch.cat([x, torch.zeros((1, max_t - x.shape[1], 50, 100), dtype=x.dtype)], dim=1)
        if x.shape[1] < max_t
        else x
        for x in norm_xs
    ]

    batch_x = torch.stack(padded_xs, dim=0)  # (B, 1, max_T, 50, 100)
    flat_targets = torch.cat(targets, dim=0)
    return (
        batch_x,
        flat_targets,
        torch.tensor(in_lens, dtype=torch.long),
        torch.tensor(tgt_lens, dtype=torch.long),
        list(transcripts),
    )
