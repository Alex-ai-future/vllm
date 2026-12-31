# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decide how far a request can keep KV after a connector load failure."""

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.outputs import KVLoadGroupTransfer


def load_group_failed_block_ids(group: KVLoadGroupTransfer) -> set[int]:
    return set(group.attempted_block_ids) - set(group.succeeded_block_ids)


def group_load_recovery_tokens(
    blocks: Sequence[KVCacheBlock],
    load_group: KVLoadGroupTransfer,
    block_size: int,
    num_computed_tokens: int,
    *,
    state_dependent: bool = False,
) -> int | None:
    """Tokens this group can keep, or None if the load did not fail here.

    Rewind to the first failed attempted block when every earlier computed
    block is present. A null hole before that block, a missing failed block,
    or recurrent state dependence requires recomputing from token 0.
    """
    failed = load_group_failed_block_ids(load_group)
    if not failed:
        return None
    if state_dependent:
        return 0

    num_blocks = min(len(blocks), cdiv(num_computed_tokens, block_size))
    fail_idx: int | None = None
    for idx, block in enumerate(blocks[:num_blocks]):
        if block.is_null or block.block_id not in failed:
            continue
        fail_idx = idx
        break
    if fail_idx is None:
        return 0
    if any(block.is_null for block in blocks[:fail_idx]):
        return 0
    return fail_idx * block_size


def request_load_recovery_tokens(
    group_blocks: Sequence[Sequence[KVCacheBlock]],
    load_groups: Sequence[KVLoadGroupTransfer],
    group_block_sizes: Sequence[int],
    num_computed_tokens: int,
    state_dependent: Sequence[bool],
) -> int | None:
    """Most conservative recovery point across the request's KV cache groups."""
    if len(load_groups) != len(group_blocks):
        return 0

    recovery: int | None = None
    for blocks, load_group, block_size, is_state in zip(
        group_blocks, load_groups, group_block_sizes, state_dependent
    ):
        group_tokens = group_load_recovery_tokens(
            blocks,
            load_group,
            block_size,
            num_computed_tokens,
            state_dependent=is_state,
        )
        if group_tokens is None:
            continue
        recovery = group_tokens if recovery is None else min(recovery, group_tokens)
    return recovery
