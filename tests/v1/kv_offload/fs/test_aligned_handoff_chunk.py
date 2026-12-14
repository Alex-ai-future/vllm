# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Aligned handoff must publish every slot of a multi-block chunk file.

An aligned handoff used to copy only the chunk's last block and still
rename that file onto the chunk key. A later full-chunk load then read
zeros for the earlier slots, at the full file length, and a later write
skipped the key because the path already existed.
"""

import os
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _make_partial_tail_request,
    _make_partial_tail_scheduler,
    _on_handoff,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockLoadStoreSpec,
    generate_store_output,
)
from tests.v1.kv_offload.fs.test_gds_worker import FakeCuFile
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    _StoreJobSink,
)
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    GPULoadStoreSpec,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs import worker as fs_worker
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.gds import worker as gds_worker
from vllm.v1.kv_offload.fs.gds.worker import GDSOffloadingWorker

_PAGE = 4096


class _ReadyEvent:
    def record(self) -> None:
        return None

    def synchronize(self) -> None:
        return None

    def query(self) -> bool:
        return True


@pytest.fixture
def posix_gds(monkeypatch: pytest.MonkeyPatch) -> bool:
    """Install the POSIX cuFile stand-in. Returns whether the host has CUDA."""
    FakeCuFile().install(monkeypatch)
    use_cuda = current_platform.is_cuda()
    if not use_cuda:
        monkeypatch.setattr(gds_worker.current_platform, "is_cuda", lambda: True)
        monkeypatch.setattr(fs_worker.torch, "Event", lambda: _ReadyEvent())
        monkeypatch.setattr(
            fs_worker.current_platform, "set_device", lambda device: None
        )
    return use_cuda


def _open_worker(
    root: str, blocks_per_file: int, use_cuda: bool
) -> tuple[GDSOffloadingWorker, FileMapper]:
    tensor = torch.zeros(
        4, _PAGE, dtype=torch.int8, device="cuda" if use_cuda else "cpu"
    )
    mapper = FileMapper(
        root_dir=os.path.join(root, "kv"),
        model_name="test",
        tokens_per_hash=16,
        blocks_per_file=blocks_per_file,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="float16",
    )
    caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=_PAGE)],
        group_data_refs=[],
    )
    worker = GDSOffloadingWorker(
        file_mapper=mapper,
        blocks_per_file=blocks_per_file,
        device=tensor.device,
        kv_caches=caches,
        root_dir=root,
        extra_config={"gds_max_io_threads": 1},
    )
    return worker, mapper


def _pattern(block_id: int) -> bytes:
    return bytes([block_id & 0xFF]) * _PAGE


def _ptrs(
    block_ids: list[int],
    block_index: int,
    *,
    groups: int = 1,
    group_at: int = 0,
) -> DevicePointers:
    group_sizes = [0] * groups
    block_indices = [0] * groups
    group_sizes[group_at] = len(block_ids)
    block_indices[group_at] = block_index
    return DevicePointers(
        ptrs=np.array(block_ids, dtype=np.uint64),
        sizes=np.full(len(block_ids), _PAGE, dtype=np.uint64),
        group_block_counts=tuple(group_sizes),
        group_data_ref_counts=tuple(1 for _ in group_sizes),
        block_indices=tuple(block_indices),
    )


def _store_then_load(
    worker: GDSOffloadingWorker,
    mapper: FileMapper,
    key,
    store_ptrs: DevicePointers,
    load_ptrs: DevicePointers,
) -> bytes:
    spec = FSLoadStoreSpec([key])
    assert worker.submit_store(1, store_ptrs, spec)
    worker.wait({1})
    assert worker.submit_load(2, spec, load_ptrs)
    worker.wait({2})
    with open(mapper.get_file_name(key), "rb") as f:
        return f.read()


def _aligned_handoff(blocks_per_chunk: int, earlier: list[int], handoff_block: int):
    scheduler = _make_partial_tail_scheduler(blocks_per_chunk=blocks_per_chunk)
    group_at = next(
        i
        for i, group in enumerate(scheduler.config.kv_group_configs)
        if group.requires_cow_source
    )
    group = scheduler.config.kv_group_configs[group_at]
    boundary = group.tokens_per_chunk
    request = _make_partial_tail_request(scheduler, num_tokens=boundary)
    need = boundary // scheduler.config.tokens_per_hash
    if len(request.block_hashes) < need:
        request.block_hashes.extend(
            BlockHash(f"x{i}".encode()) for i in range(len(request.block_hashes), need)
        )
    # The last table slot differs from the block the cache manager hands off.
    scheduler._req_status["req"].group_states[group_at].block_ids[:] = earlier + [
        handoff_block + 1
    ]
    manager = cast(Any, scheduler.manager)
    manager.prepare_store.side_effect = lambda keys, req_context, trigger, **_: (
        generate_store_output(keys)
    )
    sink = _StoreJobSink(scheduler, StoreTrigger.ON_HANDOFF)
    _on_handoff(scheduler).build_store_jobs(
        SimpleNamespace(
            kv_connector_block_state=KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads={
                    "req": [(group.group_idx, handoff_block, boundary)]
                },
            )
        ),
        scheduler._req_status,
        sink,
    )
    [job] = sink.jobs.values()
    spec = job.src_spec
    assert isinstance(spec, GPULoadStoreSpec)
    assert isinstance(job.dst_spec, MockLoadStoreSpec)
    [key] = job.dst_spec.offload_keys
    return spec, key, group_at


@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
def test_aligned_handoff_publishes_every_chunk_slot(
    posix_gds: bool, tmp_path, blocks_per_chunk: int
):
    """A full-chunk load of the published key returns every slot. The last
    slot is the handed-off block; earlier slots are the request's blocks.
    blocks_per_chunk=1 is that one block."""
    earlier = [0x21 + i for i in range(blocks_per_chunk - 1)]
    handoff_block = 0x99
    spec, key, group_at = _aligned_handoff(blocks_per_chunk, earlier, handoff_block)
    expected_ids = earlier + [handoff_block]
    worker, mapper = _open_worker(str(tmp_path), blocks_per_chunk, posix_gds)
    try:
        data = _store_then_load(
            worker,
            mapper,
            key,
            _ptrs(
                [int(b) for b in spec.block_ids],
                int(spec.block_indices[group_at]),
                groups=len(spec.group_sizes),
                group_at=group_at,
            ),
            _ptrs(
                expected_ids,
                0,
                groups=len(spec.group_sizes),
                group_at=group_at,
            ),
        )
    finally:
        worker.shutdown()

    expected = b"".join(_pattern(bid) for bid in expected_ids)
    assert len(data) == len(expected)
    assert data == expected


def test_full_chunk_store_load_roundtrip(posix_gds: bool, tmp_path):
    """A store that covers every slot publishes those bytes, a full load
    reads them back, and a later store of the same key leaves the file."""
    blocks_per_chunk = 4
    block_ids = [0x10, 0x21, 0x32, 0x43]
    key = make_offload_key(b"fullchunk", 0)
    worker, mapper = _open_worker(str(tmp_path), blocks_per_chunk, posix_gds)
    try:
        ptrs = _ptrs(block_ids, 0)
        data = _store_then_load(worker, mapper, key, ptrs, ptrs)
        assert data == b"".join(_pattern(bid) for bid in block_ids)
        assert worker.submit_store(
            3, _ptrs([0xAB] * blocks_per_chunk, 0), FSLoadStoreSpec([key])
        )
        worker.wait({3})
        with open(mapper.get_file_name(key), "rb") as f:
            assert f.read() == data
    finally:
        worker.shutdown()
