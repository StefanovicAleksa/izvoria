# Path: app/features/diarization/data/nemo_memory_patch.py

"""
Keeps NeMo's multiscale clustering from taking 10+ GB of RAM on a long recording.

Before clustering, NeMo maps every segment of each scale onto the nearest base-scale segment
(`offline_clustering.get_argmin_mat`). It does so by tiling both anchor vectors into full base x scale matrices and
taking the argmin of their difference: four dense matrices per scale, built on the CPU. For a 2h15m live trading
session (29,169 base segments, 9,589 at the long scale) that peaked above 12 GB and got the appliance killed by the
kernel's out-of-memory killer, and it grows with the square of the recording's length.

`blockwise_argmin_mat` computes the same thing a block of base segments at a time, so memory stays at about
BLOCK_ROWS x segments (~150 MB), with the same result: the same comparison and the same tie rule (torch.argmin
returns the first index). `install()` puts it in place of NeMo's function; offline_clustering looks the name up at
call time, so its callers (get_scale_interpolated_embs, getMultiscaleClusteringAffinity) use it from then on.
"""

import logging
from typing import List

import torch

logger = logging.getLogger(__name__)

BLOCK_ROWS = 2048


def blockwise_argmin_mat(timestamps_in_scales: List[torch.Tensor]) -> List[torch.Tensor]:
    anchors = [torch.mean(stamps, dim=1) for stamps in timestamps_in_scales]
    base = anchors[-1]
    mapping = []
    for scale_anchor in anchors:
        blocks = [
            torch.argmin(torch.abs(scale_anchor.unsqueeze(0) - base[start:start + BLOCK_ROWS].unsqueeze(1)), dim=1)
            for start in range(0, base.shape[0], BLOCK_ROWS)
        ]
        mapping.append(torch.cat(blocks) if blocks else torch.empty(0, dtype=torch.long, device=base.device))
    return mapping


def install() -> None:
    """Idempotent; called just before NeMo's diarizer is built."""
    # noinspection PyPackageRequirements
    from nemo.collections.asr.parts.utils import offline_clustering
    if offline_clustering.get_argmin_mat is not blockwise_argmin_mat:
        offline_clustering.get_argmin_mat = blockwise_argmin_mat
        logger.info("NeMo get_argmin_mat replaced by the blockwise version (bounded memory on long recordings).")
