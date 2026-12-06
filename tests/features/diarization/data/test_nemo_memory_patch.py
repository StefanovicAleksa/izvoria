# Path: tests/features/diarization/data/test_nemo_memory_patch.py

import sys
import types
from unittest.mock import patch

import pytest
import torch

from app.features.diarization.data import nemo_memory_patch
from app.features.diarization.data.nemo_memory_patch import blockwise_argmin_mat, install


def _nemo_reference(timestamps_in_scales):
    """NeMo 3.0's get_argmin_mat, verbatim apart from names: the dense version the patch replaces."""
    anchors = [torch.mean(stamps, dim=1) for stamps in timestamps_in_scales]
    base = anchors[-1]
    out = []
    for scale in anchors:
        curr_mat = torch.tile(scale, (base.shape[0], 1))
        base_mat = torch.tile(base, (scale.shape[0], 1)).t()
        out.append(torch.argmin(torch.abs(curr_mat - base_mat), dim=1))
    return out


def _scale(count, window, shift, start=0.0, dtype=torch.float64):
    starts = start + torch.arange(count, dtype=dtype) * shift
    return torch.stack([starts, starts + window], dim=1)


class TestBlockwiseArgminMat:
    @pytest.mark.parametrize("base_count", [1, 7, 2047, 2048, 2049, 5000])
    def test_matches_nemo_on_regular_scales(self, base_count):
        scales = [_scale(max(1, base_count // 3), 1.5, 0.75), _scale(base_count, 0.5, 0.25)]

        got = blockwise_argmin_mat(scales)

        for mine, theirs in zip(got, _nemo_reference(scales)):
            assert torch.equal(mine, theirs)

    def test_matches_nemo_on_ties_and_unsorted_gappy_timestamps(self):
        """Equidistant anchors resolve to the first index, as torch.argmin does in NeMo's dense version."""
        torch.manual_seed(0)
        long_scale = torch.tensor([[0.0, 2.0], [2.0, 4.0], [10.0, 12.0], [1.0, 3.0]], dtype=torch.float64)
        base = torch.rand(3000, 1, dtype=torch.float64) * 14
        base_scale = torch.cat([base, base + 0.5], dim=1)
        base_scale[:4] = torch.tensor([[1.75, 2.25], [2.75, 3.25], [0.75, 1.25], [6.75, 7.25]])

        for mine, theirs in zip(blockwise_argmin_mat([long_scale, base_scale]),
                                _nemo_reference([long_scale, base_scale])):
            assert torch.equal(mine, theirs)

    def test_compares_one_block_of_base_segments_at_a_time(self):
        scales = [_scale(100, 1.5, 0.75), _scale(5000, 0.5, 0.25)]
        widest = []
        real_abs = torch.abs

        def recording_abs(tensor):
            widest.append(tensor.shape)
            return real_abs(tensor)

        with patch.object(nemo_memory_patch.torch, "abs", side_effect=recording_abs):
            blockwise_argmin_mat(scales)

        assert max(shape[0] for shape in widest) == nemo_memory_patch.BLOCK_ROWS
        assert len(widest) == 2 * 3    # two scales, ceil(5000 / 2048) blocks each


class TestInstall:
    def test_replaces_nemos_function_once(self):
        fake = types.ModuleType("offline_clustering")
        original = object()
        fake.get_argmin_mat = original
        modules = {
            "nemo": types.ModuleType("nemo"),
            "nemo.collections": types.ModuleType("nemo.collections"),
            "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
            "nemo.collections.asr.parts": types.ModuleType("nemo.collections.asr.parts"),
            "nemo.collections.asr.parts.utils": types.ModuleType("nemo.collections.asr.parts.utils"),
            "nemo.collections.asr.parts.utils.offline_clustering": fake,
        }
        modules["nemo.collections.asr.parts.utils"].offline_clustering = fake

        with patch.dict(sys.modules, modules):
            install()
            install()

        assert fake.get_argmin_mat is blockwise_argmin_mat
