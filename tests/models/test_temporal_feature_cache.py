# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The streaming feature cache of a video model must not change its outputs."""

from __future__ import annotations

import pytest
import torch

from rfdetr import RFDETRNano

RESOLUTION = 384
OFFSETS = (2, 4)


@pytest.fixture(scope="module")
def video_model() -> torch.nn.Module:
    """Build a 3-frame nano detector on CPU whose fusion is not the identity."""
    torch.manual_seed(0)
    model = RFDETRNano(
        pretrain_weights=None, num_classes=1, device="cpu", resolution=RESOLUTION, temporal_frames=len(OFFSETS) + 1
    ).model.model
    for block in model.backbone[0].temporal_fusion.blocks:
        torch.nn.init.normal_(block.mix.weight, std=0.05)
    return model.eval()


def _stream(num_frames: int) -> list[torch.Tensor]:
    """Stack each frame with the frames ``OFFSETS`` back, repeating the frame itself before the stream is that long."""
    torch.manual_seed(1)
    frames = [torch.randn(3, RESOLUTION, RESOLUTION) for _ in range(num_frames)]
    return [
        torch.cat([frames[t]] + [frames[t - off] if t >= off else frames[t] for off in OFFSETS])[None]
        for t in range(num_frames)
    ]


def test_cached_stream_matches_uncached(video_model: torch.nn.Module) -> None:
    """Every frame of a stream gives the same predictions with the cache on, and passes the encoder once."""
    backbone = video_model.backbone[0]
    samples = _stream(8)
    with torch.no_grad():
        expected = [video_model(sample) for sample in samples]
        backbone.set_temporal_feature_cache(max(OFFSETS) + 1)
        try:
            cached = [video_model(sample) for sample in samples]
        finally:
            misses, hits = backbone.temporal_cache_misses, backbone.temporal_cache_hits
            held = len(backbone._temporal_cache)
            backbone.set_temporal_feature_cache(0)

    for want, got in zip(expected, cached):
        for key in ("pred_logits", "pred_boxes"):
            assert torch.allclose(want[key], got[key], atol=1e-4), f"{key} changed with the feature cache"
    assert misses == len(samples)
    assert hits == len(samples) * len(OFFSETS)
    assert held == max(OFFSETS) + 1


def test_cache_is_dropped_when_the_mode_changes(video_model: torch.nn.Module) -> None:
    """Switching modes discards features computed before it, and training never reads the cache."""
    backbone = video_model.backbone[0]
    backbone.set_temporal_feature_cache(4)
    try:
        with torch.no_grad():
            video_model(_stream(1)[0])
        assert backbone._temporal_cache
        video_model.train()
        assert not backbone._temporal_cache
        video_model.eval()
    finally:
        backbone.set_temporal_feature_cache(0)
