"""`GroupedFusion` — reconstructed to match `ml/train_multitask_fusion.py`.

The training script defines the module against globals (`GROUPS`, `sl`, `D`,
`HEADS`). Here the same graph is rebuilt from `fusion_meta.json`, so the layer
names and shapes line up with the saved `state_dict` exactly:

    proj.<group>.{weight,bias}   Linear(len(group_cols) -> d_model)
    type_emb                     (n_groups, d_model)
    attn.layers.{0,1}.*          TransformerEncoderLayer x2
    gate.{weight,bias}           Linear(d_model -> 1)
    cls_head.{0,3}.*             Linear(d_model->32) / Linear(32->n_classes)
    reg_head.{0,3}.*             Linear(d_model->32) / Linear(32->n_reg)
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Architecture constants that are not recorded in fusion_meta.json. These are
# part of the graph, not tunable preprocessing — they must match
# train_multitask_fusion.py exactly or the state_dict will not load.
DIM_FEEDFORWARD = 64  # train_multitask_fusion.py: TransformerEncoderLayer(...)
NUM_LAYERS = 2        # train_multitask_fusion.py: TransformerEncoder(..., num_layers=2)
DROPOUT = 0.1
HEAD_HIDDEN = 32
HEAD_DROPOUT = 0.2


class GroupedFusion(nn.Module):
    """Modality-group cross-attention + gated fusion + cls/reg heads.

    The gate is a softmax over the four modality tokens; those weights are the
    per-modality explanation surfaced by `/predict/fusion`.
    """

    def __init__(
        self,
        groups: dict[str, list[str]],
        d_model: int,
        heads: int,
        n_classes: int,
        n_reg: int,
    ) -> None:
        super().__init__()
        self.group_names = list(groups.keys())

        # Contiguous slice of the scaled feature vector owned by each group.
        slices: list[tuple[int, int]] = []
        cursor = 0
        for cols in groups.values():
            slices.append((cursor, cursor + len(cols)))
            cursor += len(cols)
        self.slices = slices
        self.n_features = cursor

        self.proj = nn.ModuleDict(
            {g: nn.Linear(len(cols), d_model) for g, cols in groups.items()}
        )
        self.type_emb = nn.Parameter(torch.randn(len(groups), d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.attn = nn.TransformerEncoder(enc, num_layers=NUM_LAYERS)
        self.gate = nn.Linear(d_model, 1)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, n_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, n_reg),
        )

    def forward(
        self, x: torch.Tensor, return_gate: bool = False
    ) -> tuple[torch.Tensor, ...]:
        toks = [
            self.proj[g](x[:, a:b]) + self.type_emb[k]
            for k, (g, (a, b)) in enumerate(zip(self.group_names, self.slices))
        ]
        h = self.attn(torch.stack(toks, dim=1))              # (B, n_groups, D)
        gate = torch.softmax(self.gate(h).squeeze(-1), dim=1)  # (B, n_groups)
        fused = (h * gate.unsqueeze(-1)).sum(1)
        c, r = self.cls_head(fused), self.reg_head(fused)
        return (c, r, gate) if return_gate else (c, r)
