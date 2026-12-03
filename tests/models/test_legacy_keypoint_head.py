# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the inference-only legacy (pre-1.12 VIAME) keypoint head."""

from unittest.mock import MagicMock

import pytest
import torch

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models.heads.legacy_keypoint import LegacyKeypointHead, legacy_num_keypoints_from_state_dict
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.postprocess import PostProcess
from rfdetr.utilities.tensors import NestedTensor

_HIDDEN_DIM = 8
_BATCH = 2
_QUERIES = 3


def _model(legacy_head: LegacyKeypointHead | None, bbox_reparam: bool = True) -> LWDETR:
    """Build an LWDETR around a mocked backbone and transformer."""
    backbone = MagicMock()
    backbone.return_value = (
        [NestedTensor(torch.zeros(_BATCH, _HIDDEN_DIM, 4, 4), torch.zeros(_BATCH, 4, 4, dtype=torch.bool))],
        [torch.zeros(_BATCH, _HIDDEN_DIM, 4, 4)],
        None,
    )
    transformer = MagicMock()
    transformer.d_model = _HIDDEN_DIM
    torch.manual_seed(0)
    transformer.return_value = (
        torch.randn(2, _BATCH, _QUERIES, _HIDDEN_DIM),
        torch.rand(2, _BATCH, _QUERIES, 4),
        torch.zeros(_BATCH, _QUERIES, _HIDDEN_DIM),
        torch.zeros(_BATCH, _QUERIES, 4),
        None,
    )
    return LWDETR(
        backbone=backbone,
        transformer=transformer,
        segmentation_head=None,
        num_classes=2,
        num_queries=_QUERIES,
        aux_loss=False,
        bbox_reparam=bbox_reparam,
        legacy_keypoint_head=legacy_head,
    )


def test_state_dict_keys_match_the_old_head() -> None:
    """The head registers under the names old checkpoints use, and its size is recovered from them."""
    model = _model(LegacyKeypointHead(_HIDDEN_DIM, num_keypoints=2))
    state = model.state_dict()

    head_keys = sorted(key for key in state if key.startswith("keypoint_head."))
    assert head_keys == sorted(
        f"keypoint_head.{branch}.layers.{layer}.{param}"
        for branch in ("coord_embed", "vis_embed")
        for layer in range(3)
        for param in ("weight", "bias")
    )
    assert state["keypoint_head.coord_embed.layers.2.weight"].shape == (4, _HIDDEN_DIM)
    assert legacy_num_keypoints_from_state_dict(state) == 2


def test_models_without_the_head_are_unchanged() -> None:
    """No legacy head means no extra weights and no keypoint output."""
    model = _model(None)

    assert model.keypoint_head is None
    assert not any(key.startswith("keypoint_head.") for key in model.state_dict())
    assert legacy_num_keypoints_from_state_dict(model.state_dict()) == 0
    assert "pred_keypoints" not in model.eval()(torch.ones(_BATCH, 3, 8, 8))


@pytest.mark.parametrize("bbox_reparam", [True, False])
def test_forward_anchors_keypoints_at_the_reference_box(bbox_reparam: bool) -> None:
    """Keypoints are the head's deltas applied to the last decoder layer's reference boxes."""
    head = LegacyKeypointHead(_HIDDEN_DIM, num_keypoints=2)
    model = _model(head, bbox_reparam=bbox_reparam).eval()
    hs, ref = model.transformer.return_value[:2]

    keypoints = model(torch.ones(_BATCH, 3, 8, 8))["pred_keypoints"]

    delta = head.coord_embed(hs[-1]).reshape(_BATCH, _QUERIES, 2, 2)
    center = ref[-1][..., None, :2]
    expected_xy = delta * ref[-1][..., None, 2:] + center if bbox_reparam else (delta + center).sigmoid()
    assert keypoints.shape == (_BATCH, _QUERIES, 2, 3)
    torch.testing.assert_close(keypoints[..., :2], expected_xy)
    torch.testing.assert_close(keypoints[..., 2], head.vis_embed(hs[-1]))


def test_training_forward_is_refused() -> None:
    """The head has no loss, so a training-mode forward raises instead of silently not training it."""
    model = _model(LegacyKeypointHead(_HIDDEN_DIM, num_keypoints=2)).train()

    with pytest.raises(RuntimeError, match="inference only"):
        model(torch.ones(_BATCH, 3, 8, 8))


def test_config_field_reaches_the_builder_namespace() -> None:
    """``legacy_num_keypoints`` defaults to off and is forwarded to ``build_model``."""
    assert RFDETRNanoConfig(pretrain_weights=None).legacy_num_keypoints == 0

    config = RFDETRNanoConfig(pretrain_weights=None, legacy_num_keypoints=2)
    namespace = _namespace_from_configs(config, TrainConfig(dataset_dir=".", output_dir=".", tensorboard=False))

    assert namespace.legacy_num_keypoints == 2


def _outputs(with_masks: bool) -> dict[str, torch.Tensor]:
    """Three one-class queries whose keypoint x and mask column encode the query index."""
    keypoints = torch.zeros((1, 3, 2, 3))
    masks = torch.full((1, 3, 4, 4), -1.0)
    for query in range(3):
        keypoints[0, query, :, 0] = (query + 1) / 10
        keypoints[0, query, :, 1] = 0.5
        masks[0, query, :, query] = 1.0
    outputs = {
        "pred_logits": torch.tensor([[[2.0], [0.0], [1.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]] * 3]),
        "pred_keypoints": keypoints,
    }
    if with_masks:
        outputs["pred_masks"] = masks
    return outputs


@pytest.mark.parametrize("with_masks", [False, True])
def test_postprocess_scales_keypoints_and_keeps_scores(with_masks: bool) -> None:
    """Keypoints follow the score order in pixels with a visibility probability; scores are not fused."""
    (result,) = PostProcess(num_select=3)(_outputs(with_masks), torch.tensor([[10, 20]]))

    assert ("masks" in result) == with_masks
    assert "keypoint_precision_cholesky" not in result
    torch.testing.assert_close(result["scores"], torch.tensor([2.0, 1.0, 0.0]).sigmoid())
    # Queries rank 0, 2, 1 by score; x = (query + 1) / 10 of a 20 px wide image.
    torch.testing.assert_close(result["keypoints"][:, 0, 0], torch.tensor([2.0, 6.0, 4.0]))
    torch.testing.assert_close(result["keypoints"][:, 0, 1], torch.full((3,), 5.0))
    torch.testing.assert_close(result["keypoints"][..., 2], torch.full((3, 2), 0.5))


def test_postprocess_threshold_keeps_masks_and_keypoints_aligned() -> None:
    """A score threshold drops the same rows from the masks and the keypoints."""
    (result,) = PostProcess(num_select=3)(_outputs(True), torch.tensor([[4, 4]]), score_threshold=0.6)

    assert result["scores"].shape == (2,)
    assert result["masks"].shape[0] == 2
    torch.testing.assert_close(result["keypoints"][:, 0, 0], torch.tensor([0.4, 1.2]))
