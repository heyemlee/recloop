"""The deep multi-task ranker's network (design §24.1): embeddings, DCN-v2, target attention, MMoE.

`Config` switches the blocks on, so each can be ablated (design §24.5, stage 3):

  inputs     an embedding of FIELD_DIM per categorical field (features.CATEGORICAL; index 0 =
             missing, a zero vector), the user's (USER_DIM; 0 = not in train, a zero vector) and
             the video's (VIDEO_DIM; videos outside the vocabulary share index 1, 0 pads)
             embeddings and the numeric features, concatenated
  attention  DIN's activation unit (Zhou et al., KDD 2018): the candidate's item vector [video,
             tag] is the query, the user's clicked videos' item vectors are the keys; an MLP over
             [k, q, k * q, k - q] scores each key, a softmax over the keys that are not padding
             weighs them, and their weighted sum joins the inputs
  cross      DCN-v2's full-rank cross layers (Wang et al., WWW 2021): x_{l+1} = x0 * (W x_l + b)
             + x_l, stacked before the bottom
  bottom     one MLP shared by the tasks, or MMoE (Ma et al., KDD 2018): EXPERTS such MLPs mixed
             for each task by a softmax gate on the same input
  towers     an MLP per task, ending in its logit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

FIELD_DIM, USER_DIM, VIDEO_DIM, TAG_DIM = 16, 16, 32, 16
ITEM_DIM = VIDEO_DIM + TAG_DIM
HIDDEN = (256, 128)
TOWER = 64
EXPERTS = 4
CROSS_LAYERS = 3
ATTENTION_HIDDEN = 64


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    cross: bool = False
    attention: bool = False
    mmoe: bool = False


@dataclass(frozen=True)
class Sizes:
    fields: tuple[int, ...]  # each categorical field's vocabulary (codes + 1; 0 = missing)
    users: int  # 0 = not in train
    videos: int  # 0 = padding, 1 = outside the vocabulary
    tags: int  # the tag field's vocabulary
    numeric: int


def mlp(sizes: tuple[int, ...]) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


def din(unit: nn.Module, q: torch.Tensor, k: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """DIN's attention: query q (B, I) over keys k (B, L, I), the keys where keep (B, L); (B, I).
    `unit` scores each key from [k, q, k * q, k - q]; no keys gives a zero vector."""
    q = q[:, None, :].expand_as(k)
    score = unit(torch.cat([k, q, k * q, k - q], -1)).squeeze(-1)  # (B, L)
    w = torch.softmax(score.masked_fill(~keep, -1e9), -1) * keep
    return (w[..., None] * k).sum(1)


class Ranker(nn.Module):
    def __init__(self, cfg: Config, sizes: Sizes):
        super().__init__()
        self.cfg = cfg
        self.fields = nn.Embedding(sum(sizes.fields), FIELD_DIM)
        offsets = np.r_[0, np.cumsum(sizes.fields)[:-1]]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))
        self.user = nn.Embedding(sizes.users, USER_DIM, padding_idx=0)
        self.video = nn.Embedding(sizes.videos, VIDEO_DIM, padding_idx=0)
        d = len(sizes.fields) * FIELD_DIM + USER_DIM + VIDEO_DIM + sizes.numeric
        if cfg.attention:
            self.tag = nn.Embedding(sizes.tags, TAG_DIM, padding_idx=0)
            self.unit = nn.Sequential(mlp((4 * ITEM_DIM, ATTENTION_HIDDEN)), nn.Linear(ATTENTION_HIDDEN, 1))  # fmt: skip
            d += ITEM_DIM
        if cfg.cross:
            self.cross = nn.ModuleList(nn.Linear(d, d) for _ in range(CROSS_LAYERS))
        self.bottoms = nn.ModuleList(mlp((d, *HIDDEN)) for _ in range(EXPERTS if cfg.mmoe else 1))
        if cfg.mmoe:
            self.gates = nn.ModuleList(nn.Linear(d, EXPERTS) for _ in cfg.tasks)
        self.towers = nn.ModuleList(
            nn.Sequential(mlp((HIDDEN[-1], TOWER)), nn.Linear(TOWER, 1)) for _ in cfg.tasks
        )

    def attend(self, video, tag, seq_video, seq_tag) -> torch.Tensor:
        q = torch.cat([self.video(video), self.tag(tag)], -1)  # (B, I)
        k = torch.cat([self.video(seq_video), self.tag(seq_tag)], -1)  # (B, L, I)
        return din(self.unit, q, k, seq_video != 0)

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """(B, tasks) logits."""
        cats = b["cats"]
        parts = [
            (self.fields(cats + self.offsets) * (cats > 0)[..., None]).flatten(1),
            self.user(b["user"]),
            self.video(b["video"]),
            b["num"],
        ]
        if self.cfg.attention:
            parts.append(self.attend(b["video"], b["tag"], b["seq_video"], b["seq_tag"]))
        x0 = torch.cat(parts, 1)
        x = x0
        if self.cfg.cross:
            for layer in self.cross:
                x = x0 * layer(x) + x
        if self.cfg.mmoe:
            experts = torch.stack([e(x) for e in self.bottoms], 1)  # (B, E, H)
            hs = [(torch.softmax(g(x), -1)[..., None] * experts).sum(1) for g in self.gates]
        else:
            hs = [self.bottoms[0](x)] * len(self.towers)
        return torch.cat([t(h) for t, h in zip(self.towers, hs, strict=True)], 1)
