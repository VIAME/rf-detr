# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-query keypoint head of the pre-1.12 VIAME fork, kept so its checkpoints still run (inference only)."""

from __future__ import annotations

import torch
from torch import nn

from rfdetr.models.math import MLP


def legacy_num_keypoints_from_state_dict(state_dict: dict) -> int:
    """Return the keypoint count of a legacy keypoint head in ``state_dict``, or 0 when it has none."""
    prefix = "keypoint_head.vis_embed.layers."
    layers = [
        (int(key[len(prefix) :].split(".", 1)[0]), value)
        for key, value in state_dict.items()
        if key.startswith(prefix) and key.endswith(".weight")
    ]
    if not layers:
        return 0
    # The last visibility layer emits one logit per keypoint.
    return int(max(layers, key=lambda item: item[0])[1].shape[0])


class LegacyKeypointHead(nn.Module):
    """Predict ``num_keypoints`` class-agnostic keypoints per object query.

    Args:
        hidden_dim: Feature dimension of the decoder output.
        num_keypoints: Number of keypoints predicted per query.
        num_layers: Number of layers in each MLP branch.
    """

    def __init__(self, hidden_dim: int, num_keypoints: int, num_layers: int = 3) -> None:
        super().__init__()
        if num_keypoints < 1:
            raise ValueError(f"num_keypoints must be >= 1, got {num_keypoints}")
        self.num_keypoints = num_keypoints
        self.coord_embed = MLP(hidden_dim, hidden_dim, num_keypoints * 2, num_layers)
        self.vis_embed = MLP(hidden_dim, hidden_dim, num_keypoints, num_layers)

    def forward(self, hs: torch.Tensor, ref_unsigmoid: torch.Tensor, bbox_reparam: bool) -> torch.Tensor:
        """Decode keypoints anchored at each query's reference box.

        Args:
            hs: Decoder hidden states of shape ``(..., Q, C)``.
            ref_unsigmoid: Reference boxes of shape ``(..., Q, 4)`` as ``(cx, cy, w, h)``.
            bbox_reparam: Whether the model uses the reparametrised box convention.

        Returns:
            Tensor of shape ``(..., Q, num_keypoints, 3)`` holding normalized ``(x, y)`` and a visibility logit.
        """
        coord_delta = self.coord_embed(hs)
        coord_delta = coord_delta.reshape(*coord_delta.shape[:-1], self.num_keypoints, 2)
        vis_logit = self.vis_embed(hs)
        vis_logit = vis_logit.reshape(*vis_logit.shape[:-1], self.num_keypoints, 1)
        ref_cxcy = ref_unsigmoid[..., :2].unsqueeze(-2)
        if bbox_reparam:
            keypoints_xy = coord_delta * ref_unsigmoid[..., 2:4].unsqueeze(-2) + ref_cxcy
        else:
            keypoints_xy = (coord_delta + ref_cxcy).sigmoid()
        return torch.cat([keypoints_xy, vis_logit], dim=-1)
