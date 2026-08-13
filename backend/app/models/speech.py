"""`SpeechCNN` — reconstructed to match `ml/train_speech_cnn.py`.

Attribute names (`f`, `pool`, `head`) are load-bearing: they are the prefixes
of every key in `speech_cnn_best.pth`. Four conv blocks 1->32->64->128->128,
global average pool, then a 128->64->n head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CHANNELS = (1, 32, 64, 128, 128)  # train_speech_cnn.py: blk(1,32) ... blk(128,128)
HEAD_HIDDEN = 64
HEAD_DROPOUT = 0.3


def _block(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1),
        nn.BatchNorm2d(co),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SpeechCNN(nn.Module):
    """Log-mel spectrogram CNN over `n` emotion classes."""

    def __init__(self, n: int = 8) -> None:
        super().__init__()
        self.f = nn.Sequential(
            *(_block(ci, co) for ci, co in zip(CHANNELS, CHANNELS[1:]))
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CHANNELS[-1], HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, n),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.f(x)))
