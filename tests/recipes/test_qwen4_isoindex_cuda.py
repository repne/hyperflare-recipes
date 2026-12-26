# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA kernel and CUDA-graph replay tests for Qwen4-35B-A3B IsoIndex metadata and checkpoints."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
import triton

from hyperflare_recipes.recipes.qwen38 import state as state_mod
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
from hyperflare_recipes.recipes.qwen38.draft_state import DraftMetadata
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.recipes.qwen38.speculative_state import PreparedVerificationState
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _isoindex_metadata_pool(
    slots: int, device: torch.device, *, speculative_tokens: int = 0, lsb_bits: int = 4
) -> HybridStatePool:
    """Allocate a CUDA HybridStatePool configured with page_size=128 and IsoIndex metadata flags.

    Uses b12x.attention.isoindex when available; otherwise builds a real 128-token
    HybridStatePool and tags its layout with ``isoindex_lsb_bits`` so metadata kernels
    still execute on real CUDA storage.
    """
    try:
        return HybridStatePool.allocate(
            slots,
            device,
            speculative_tokens=speculative_tokens,
            world_size=1,
            geometry=G,
            page_size=128,
            position_axes=1,
            isoindex_lsb_bits=lsb_bits,
        )
    except ImportError:
        pool = HybridStatePool.allocate(
            slots,
            device,
            speculative_tokens=speculative_tokens,
            world_size=1,
            geometry=G,
            page_size=128,
            position_axes=3,
            isoindex_lsb_bits=None,
        )
        return replace(pool, layout=replace(pool.layout, isoindex_lsb_bits=lsb_bits, position_axes=1))


@CUDA
@pytest.mark.parametrize("vision", [False, True])
@torch.no_grad()
def test_isoindex_decoder_metadata_128_pages_and_sentinels_cuda_graph(vision):
    """_metadata populates 128-token slot_mapping and IsoIndex sentinel tensors under CUDA graph replay."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    pool = _isoindex_metadata_pool(5, device, speculative_tokens=0, lsb_bits=4)
    requests = DeviceRequestState.allocate(
        device,
        consumed_tokens=pool.consumed_tokens[1:5, 0],
        ple_history=pool.ple_history[1:5],
    )
    inputs = DecoderInputs.allocate(device, context=512, tokens=256, capacity=4, vision=vision, page_size=128)
    inputs.request_state_rows[:, 0] = torch.arange(1, 5, device=device)

    prefill = PreparedDecoderState(inputs, requests, pool, tokens=256, rows=1, mode="prefill")
    decode = PreparedDecoderState(inputs, requests, pool, tokens=4, rows=4, mode="decode")
    assert prefill.page_size == 128 and prefill.has_isoindex is True
    assert decode.page_size == 128 and decode.has_isoindex is True

    # Capture outputs into persistent device buffers to assert exact values after CUDA graph replay.
    p_req = torch.empty((256,), dtype=torch.int64, device=device)
    p_iso_req = torch.empty((256,), dtype=torch.int64, device=device)
    p_iso_pos = torch.empty((256,), dtype=torch.int64, device=device)
    p_iso_seq = torch.empty((2,), dtype=torch.int32, device=device)
    p_iso_raw = torch.empty((2,), dtype=torch.int64, device=device)
    p_slots = torch.empty((256,), dtype=torch.int64, device=device)

    d_req = torch.empty((4,), dtype=torch.int64, device=device)
    d_iso_req = torch.empty((4,), dtype=torch.int64, device=device)
    d_iso_pos = torch.empty((4,), dtype=torch.int64, device=device)
    d_iso_seq = torch.empty((5,), dtype=torch.int32, device=device)
    d_iso_raw = torch.empty((5,), dtype=torch.int64, device=device)
    d_slots = torch.empty((4,), dtype=torch.int64, device=device)

    prefill.functional()
    decode.functional()

    def run_prefill():
        rt = prefill.begin_runtime()
        p_req.copy_(rt.qsa.request_ids)
        p_iso_req.copy_(rt.qsa.iso_request_ids)
        p_iso_pos.copy_(rt.qsa.iso_query_positions)
        p_iso_seq.copy_(rt.qsa.iso_sequence_lengths)
        p_iso_raw.copy_(rt.qsa.iso_raw_state_slot_ids)
        p_slots.copy_(rt.qsa.slot_mapping)

    def run_decode():
        rt = decode.begin_runtime()
        d_req.copy_(rt.qsa.request_ids)
        d_iso_req.copy_(rt.qsa.iso_request_ids)
        d_iso_pos.copy_(rt.qsa.iso_query_positions)
        d_iso_seq.copy_(rt.qsa.iso_sequence_lengths)
        d_iso_raw.copy_(rt.qsa.iso_raw_state_slot_ids)
        d_slots.copy_(rt.qsa.slot_mapping)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graphs = {}
    for label, fn in (("prefill", run_prefill), ("decode", run_decode)):
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            fn()
        graphs[label] = g

    try:
        # Prefill 129 tokens crossing page 0 -> page 1 (physical pages [5, 3, 1, 7]).
        requests.admit(2, RequestAdmission(11, 9), list(range(129)))
        inputs.row_slot_ids[0] = 2
        inputs.row_generations[0] = 11
        inputs.live_rows.fill_(1)
        inputs.query_lengths[0] = 129
        inputs.token_ids[:129].copy_(torch.arange(129, device=device))
        if inputs.prefill_positions is not None:
            inputs.prefill_positions[:129].copy_(torch.arange(129, device=device)[:, None].expand(129, 3))
        inputs.page_tables[2].copy_(torch.tensor([5, 3, 1, 7], dtype=torch.int32, device=device))

        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graphs["prefill"].replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

        assert p_slots[:128].tolist() == list(range(5 * 128, 5 * 128 + 128))
        assert p_slots[128].item() == 3 * 128
        assert (p_slots[129:] == -1).all()
        assert (p_req[:129] == 0).all() and (p_req[129:] == -1).all()
        assert (p_iso_req[:129] == 0).all() and (p_iso_req[129:] == 1).all()
        assert p_iso_pos[:129].tolist() == list(range(129))
        assert (p_iso_pos[129:] == 0).all()
        assert p_iso_seq.tolist() == [129, 0]
        assert p_iso_raw.tolist() == [3, -1]

        # Decode with mixed active/inactive rows: row 0 -> slot 2 (pos 127), row 1 -> inactive (-1),
        # row 2 -> slot 0 (pos 128), row 3 -> stale generation on slot 1.
        requests.consumed_tokens[2] = 127
        requests.pending_token[2] = 700
        requests.admit(0, RequestAdmission(21, 9), [1] * 128, consumed_tokens=128)
        requests.pending_token[0] = 701
        inputs.page_tables[0].copy_(torch.tensor([9, 4, 2, 6], dtype=torch.int32, device=device))
        requests.admit(1, RequestAdmission(31, 9), [2] * 10, consumed_tokens=10)
        requests.pending_token[1] = 702

        inputs.row_slot_ids.copy_(torch.tensor([2, -1, 0, 1], dtype=torch.int32, device=device))
        inputs.row_generations.copy_(torch.tensor([11, 0, 21, 999], dtype=torch.int64, device=device))
        inputs.live_rows.fill_(4)

        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graphs["decode"].replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

        # Active decode tokens pack tightly into indices [0, 1]; indices [2, 3] are inactive sentinels.
        assert d_req.tolist() == [0, 2, -1, -1]
        assert d_iso_req.tolist() == [0, 2, 4, 4]
        assert d_iso_pos.tolist() == [127, 128, 0, 0]
        assert d_slots[:2].tolist() == [5 * 128 + 127, 4 * 128 + 0]
        assert d_slots[2:].tolist() == [-1, -1]
        assert d_iso_seq.tolist() == [128, 0, 129, 0, 0]
        assert d_iso_raw.tolist() == [3, -1, 1, -1, -1]
    finally:
        for g in graphs.values():
            g.reset()


@CUDA
@torch.no_grad()
def test_isoindex_verification_metadata_128_pages_and_sentinels_cuda_graph():
    """_verification_metadata writes packed 128-token slot_mapping and IsoIndex sentinel rows under replay."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    pool = _isoindex_metadata_pool(34, device, speculative_tokens=7, lsb_bits=4)
    requests = DeviceRequestState.allocate(
        device,
        consumed_tokens=pool.consumed_tokens[1:5, 0],
        ple_history=pool.ple_history[1:5],
    )
    inputs = DecoderInputs.allocate(device, context=512, tokens=64, capacity=4, vision=False, page_size=128)
    inputs.request_state_rows[:, 0] = torch.arange(1, 5, device=device)
    candidates = torch.arange(32, device=device, dtype=torch.int64).reshape(4, 8) + 500
    accepted = torch.ones(4, dtype=torch.int32, device=device)
    inputs.query_lengths.copy_(torch.tensor([3, 2, 0, 4], dtype=torch.int32, device=device))

    state = PreparedVerificationState(
        inputs,
        requests,
        pool,
        candidates,
        accepted,
        width=4,
        rows=4,
        token_limits=inputs.query_lengths,
        target_token_capacity=12,
    )
    assert state.page_size == 128 and state.has_isoindex is True
    state.functional()

    out_req = torch.empty((12,), dtype=torch.int64, device=device)
    out_iso_req = torch.empty((12,), dtype=torch.int64, device=device)
    out_iso_pos = torch.empty((12,), dtype=torch.int64, device=device)
    out_iso_seq = torch.empty((5,), dtype=torch.int32, device=device)
    out_iso_raw = torch.empty((5,), dtype=torch.int64, device=device)
    out_slots = torch.empty((12,), dtype=torch.int64, device=device)

    def run_verify():
        rt = state.begin_runtime(candidates)
        out_req.copy_(rt.qsa.request_ids)
        out_iso_req.copy_(rt.qsa.iso_request_ids)
        out_iso_pos.copy_(rt.qsa.iso_query_positions)
        out_iso_seq.copy_(rt.qsa.iso_sequence_lengths)
        out_iso_raw.copy_(rt.qsa.iso_raw_state_slot_ids)
        out_slots.copy_(rt.qsa.slot_mapping)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run_verify()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run_verify()

    try:
        # Row 0 -> slot 0 at pos 126 (len 3: 126, 127, 128 across page 0 -> page 1).
        requests.admit(0, RequestAdmission(5, 1), [1] * 126, consumed_tokens=126)
        requests.pending_token[0] = 600
        inputs.page_tables[0].copy_(torch.tensor([2, 7, 8, 9], dtype=torch.int32, device=device))

        # Row 1 -> slot 2 at pos 255 (len 2: 255, 256 across page 1 -> page 2).
        requests.admit(2, RequestAdmission(6, 1), [2] * 255, consumed_tokens=255)
        requests.pending_token[2] = 601
        inputs.page_tables[2].copy_(torch.tensor([1, 4, 6, 3], dtype=torch.int32, device=device))

        # Row 2 -> inactive slot (-1), Row 3 -> slot 3 at pos 10 (len 4: 10..13 on page 0).
        requests.admit(3, RequestAdmission(7, 1), [3] * 10, consumed_tokens=10)
        requests.pending_token[3] = 602
        inputs.page_tables[3].copy_(torch.tensor([11, 12, 13, 14], dtype=torch.int32, device=device))

        inputs.row_slot_ids.copy_(torch.tensor([0, 2, -1, 3], dtype=torch.int32, device=device))
        inputs.row_generations.copy_(torch.tensor([5, 6, 0, 7], dtype=torch.int64, device=device))
        inputs.live_rows.fill_(4)

        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

        # 3 + 2 + 0 + 4 = 9 active packed tokens; indices 9..11 are sentinel tail.
        assert out_req.tolist() == [0, 0, 0, 1, 1, 3, 3, 3, 3, -1, -1, -1]
        assert out_iso_req.tolist() == [0, 0, 0, 1, 1, 3, 3, 3, 3, 4, 4, 4]
        assert out_iso_pos.tolist() == [126, 127, 128, 255, 256, 10, 11, 12, 13, 0, 0, 0]
        assert out_slots[:9].tolist() == [
            2 * 128 + 126,
            2 * 128 + 127,
            7 * 128 + 0,
            4 * 128 + 127,
            6 * 128 + 0,
            11 * 128 + 10,
            11 * 128 + 11,
            11 * 128 + 12,
            11 * 128 + 13,
        ]
        assert out_slots[9:].tolist() == [-1, -1, -1]
        assert out_iso_seq.tolist() == [129, 257, 0, 14, 0]
        assert out_iso_raw.tolist() == [1, 3, -1, 4, -1]
    finally:
        graph.reset()


@CUDA
@pytest.mark.parametrize("endpoint", [1, 2, 127, 128, 129, 130, 255, 256])
@pytest.mark.parametrize("position_axes,lsb_bits", [(1, 4), (3, 2)])
@torch.no_grad()
def test_isoindex_exact_checkpoint_128_pages_and_axes_cuda_graph(endpoint, position_axes, lsb_bits):
    """Exercise _transfer, _checkpoint_raw (AXES=1/3), and _checkpoint_pages (PAGE_SIZE=128) on CUDA graphs."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    page_size = 128
    ring = 16
    lsb_cols = 64 if lsb_bits == 4 else 32
    row_bytes = 1 << 20
    backing = torch.full((6, row_bytes), 0xA5, dtype=torch.uint8, device=device)
    consumed_col = torch.zeros((6, 1), dtype=torch.int64, device=device)
    consumed_col[3, 0] = endpoint
    sources = torch.tensor([3], dtype=torch.int64, device=device)
    destinations = torch.tensor([5], dtype=torch.int64, device=device)
    operations = torch.zeros(1, dtype=torch.int32, device=device)
    expected = torch.tensor([endpoint], dtype=torch.int64, device=device)
    count = torch.ones(1, dtype=torch.int32, device=device)
    errors = torch.zeros(1, dtype=torch.int32, device=device)
    requests = torch.tensor([2], dtype=torch.int64, device=device)
    raw_slots = torch.tensor([-1], dtype=torch.int64, device=device)
    accepted = torch.ones(1, dtype=torch.int32, device=device)
    memory_capacity = torch.tensor([6, 6], dtype=torch.int64, device=device)

    all_args, raw_outputs, owned = [], [], []
    offset = 0
    for draft, axes in ((False, position_axes), (True, 3)):
        consumed = max(endpoint - int(draft), 0)
        fields = (
            ("raw_keys", (ring, 128), torch.bfloat16),
            ("raw_positions", (ring,), torch.int64),
            ("raw_rope", (ring, axes), torch.int64),
            ("raw_anchor", (1,), torch.int64),
        )
        positions = torch.arange(consumed - 5, consumed - 5 + ring, device=device)
        tags = torch.full((5, ring), -1, dtype=torch.int64, device=device)
        tags[3, positions.remainder(ring)] = positions
        for field, (_, shape, dtype) in enumerate(fields):
            size = int(torch.tensor(shape).prod().item())
            if field == 1:
                value = tags
            elif field == 3:
                value = torch.full((5,), 999, dtype=dtype, device=device)
            else:
                value = torch.arange(5 * size, device=device).reshape(5, *shape).to(dtype)
            pointers = torch.tensor([[value.data_ptr(), offset, tags.data_ptr()]], dtype=torch.int64, device=device)
            args = (
                pointers,
                backing,
                sources,
                destinations,
                operations,
                expected,
                count,
                errors,
                requests,
                raw_slots,
                row_bytes,
                size,
                ring,
                field,
                draft,
                triton.next_power_of_2(size),
                4,
                axes,
            )
            all_args.append((state_mod._checkpoint_raw, (1, 1, 1), args))
            valid = (tags[3] >= 0) & (tags[3] < consumed)
            if field == 3:
                wanted = torch.tensor([consumed - 1], dtype=dtype, device=device)
            else:
                expand = valid.reshape((ring,) + (1,) * (len(shape) - 1))
                wanted = torch.where(expand, value[3], 0 if field == 0 else -1)
            raw_outputs.append((value, wanted.clone(), offset, size, dtype))
            owned.extend((value, pointers, tags))
            offset += (size * dtype.itemsize + 255) // 256 * 256

    target_table = torch.full((4, 4), -1, dtype=torch.int32, device=device)
    draft_table = torch.full((4, 4), -1, dtype=torch.int32, device=device)
    page_expectations = []

    target_planes = (
        ((128, 2, 256), torch.float8_e4m3fn),
        ((128, 2, 256), torch.float8_e4m3fn),
        ((32, 32), torch.uint8),
        ((32, lsb_cols), torch.uint8),
        ((32,), torch.float16),
    )
    draft_planes = (
        ((128, 2, 256), torch.float8_e4m3fn),
        ((128, 2, 256), torch.float8_e4m3fn),
        ((32, 128), torch.bfloat16),
    )
    for part, planes, table in (
        (-1, target_planes, target_table),
        (0, draft_planes, draft_table),
        (1, draft_planes, draft_table),
    ):
        logical = endpoint // page_size if part < 0 else endpoint // page_size + part - 1
        required = (
            endpoint % page_size != 0
            if part < 0
            else endpoint > 1 and logical >= 0 and (part == 0 or endpoint % page_size >= 2)
        )
        if required:
            table[2, logical] = 1
            table[1, logical] = 3
        for shape, dtype in planes:
            size = int(torch.tensor(shape).prod().item()) * dtype.itemsize
            cache = (
                torch.arange(6, device=device)
                .to(dtype)
                .view(6, *([1] * len(shape)))
                .expand(6, *shape)
                .contiguous()
            )
            pointers = torch.tensor([[cache.data_ptr(), offset]], dtype=torch.int64, device=device)
            args = (
                pointers,
                backing,
                table,
                sources,
                destinations,
                operations,
                expected,
                count,
                errors,
                requests,
                raw_slots,
                row_bytes,
                size,
                4,
                part,
                1024,
                4,
                page_size,
            )
            all_args.append((state_mod._checkpoint_pages, (1, 1, triton.cdiv(size, 1024)), args))
            page_expectations.append((cache, required, offset, size))
            owned.extend((cache, pointers))
            offset += (size + 255) // 256 * 256
    assert offset <= row_bytes

    # Verify _transfer with PAGE_SIZE=128 validates target and draft page mappings without false error 8.
    state_mod._transfer[(1, triton.cdiv(row_bytes, 4096), 1)](
        backing,
        consumed_col,
        sources,
        destinations,
        operations,
        raw_slots,
        accepted,
        count,
        errors,
        expected,
        None,
        None,
        target_table,
        draft_table,
        requests,
        None,
        True,
        False,
        True,
        memory_capacity,
        4,
        row_bytes,
        1,
        5,
        0,
        consumed_col.stride(0),
        4096,
        16,
        4,
        (),
        page_size,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert errors.item() == 0

    # Reset backing[5] to 0xA5 before running the page & raw checkpoint kernels.
    backing[5].fill_(0xA5)

    def invoke():
        for kernel, grid, args in all_args:
            kernel[grid](*args, num_warps=4)

    # Snapshot slot 2 -> row 5.
    invoke()
    torch.cuda.synchronize(device)
    for _, wanted, start, size, dtype in raw_outputs:
        actual = backing[5, start : start + size * dtype.itemsize].view(dtype).view_as(wanted)
        assert torch.equal(actual, wanted)
    for cache, required, start, size in page_expectations:
        saved = backing[5, start : start + size]
        assert saved.view(cache.dtype).float().eq(1).all() if required else saved.eq(0xA5).all()

    # Restore row 5 -> slot 1 under CUDA graph replay with zero allocations.
    immutable = backing[5].clone()
    for value, _, _, _, _ in raw_outputs:
        value[2].fill_(77)
    sources.fill_(5)
    destinations.fill_(2)
    requests.fill_(1)
    raw_slots.fill_(0)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        invoke()
    torch.cuda.synchronize(device)
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    graph.reset()

    assert torch.equal(backing[5], immutable)
    for value, wanted, *_ in raw_outputs:
        assert torch.equal(value[2].reshape_as(wanted), wanted)
    for cache, required, *_ in page_expectations:
        cf = cache.float()
        assert cf[3].eq(1 if required else 3).all()
        assert cf[0].eq(0).all() and cf[1].eq(1).all() and cf[2].eq(2).all()

    # Failed transfer (errors != 0) must suppress every raw/page mutation.
    errors.fill_(8)
    before = [value.clone() for value, *_ in raw_outputs]
    invoke()
    torch.cuda.synchronize(device)
    assert all(torch.equal(value, prior) for (value, *_), prior in zip(raw_outputs, before, strict=True))

    # RESET (operation=1) clears raw state without touching page caches.
    errors.zero_()
    operations.fill_(1)
    expected.zero_()
    sources.fill_(2)
    before_pages = [cache.clone() for cache, *_ in page_expectations]
    invoke()
    torch.cuda.synchronize(device)
    for idx, (value, _, _, _, _) in enumerate(raw_outputs):
        assert value[2].eq(0 if idx % 4 == 0 else -1).all()
    assert all(
        torch.equal(cache.view(torch.uint8), prior.view(torch.uint8))
        for (cache, *_), prior in zip(page_expectations, before_pages, strict=True)
    )


@CUDA
@torch.no_grad()
def test_draft_metadata_128_token_pages_cuda():
    """DraftMetadata(page_size=128) computes exact 128-token slot_mapping across page boundaries on CUDA."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    meta = DraftMetadata(tokens=8, rows=4, context=512, device=device, page_size=128)
    slots = torch.tensor([2, 0, 3, -1], dtype=torch.int32, device=device)
    lengths = torch.tensor([3, 0, 2, 0], device=device)
    starts = torch.tensor([126, 71, 255, 0], device=device)
    tokens = torch.tensor([[901, 902, 903], [100, 101, 102], [401, 402, 403], [0, 0, 0]], device=device)
    hidden = torch.arange(12, device=device, dtype=torch.bfloat16)[:, None].expand(12, 10240).contiguous()
    rope = (torch.arange(12, device=device)[:, None] + torch.tensor([10, 20, 30], device=device)[None, :]).reshape(
        4, 3, 3
    )
    tables = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34], [41, 42, 43, 44]],
        dtype=torch.int32,
        device=device,
    )
    meta.set(slots, lengths, starts, tokens, hidden, rope, tables, capacity=3)
    torch.cuda.synchronize(device)

    assert meta.qsa.query_start_loc.tolist() == [0, 3, 3, 5, 5]
    assert meta.qsa.request_ids.tolist() == [0, 0, 0, 2, 2, -1, -1, -1]
    assert meta.qsa.query_positions[:5].tolist() == [126, 127, 128, 255, 256]
    assert meta.qsa.slot_mapping[:5].tolist() == [
        31 * 128 + 126,
        31 * 128 + 127,
        32 * 128 + 0,
        42 * 128 + 127,
        43 * 128 + 0,
    ]
    assert meta.qsa.slot_mapping[5:].tolist() == [-1, -1, -1]


def _make_synthetic_qsa_attention_inputs(
    device: torch.device,
    *,
    tokens: int,
    batch: int,
    context: int,
    pages: int,
    slots: int,
    lsb_bits: int,
    position_axes: int,
    q_heads: int = 16,
    kv_heads: int = 2,
    hidden_size: int = 256,
    seed: int = 2026,
):
    from types import SimpleNamespace
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata, QSAScratch, RotaryTables
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexQSAState

    gen = torch.Generator(device=device).manual_seed(seed)
    source = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
    scratch = QSAScratch.allocate(
        tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden_size
    )
    state = IsoIndexQSAState.allocate(
        pages=pages,
        slots=slots,
        device=device,
        lsb_bits=lsb_bits,
        page_size=128,
        position_axes=position_axes,
        draft_tokens=0,
        kv_heads=kv_heads,
    )
    metadata = QSAMetadata.allocate(
        tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True
    )
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    freqs = torch.arange(context, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]
    axes = torch.zeros((32,), dtype=torch.int64, device=device)
    axes[1:33:3] = 1
    axes[2:30:3] = 2
    rotary = RotaryTables(
        cos=freqs.cos().contiguous(),
        sin=freqs.sin().contiguous(),
        axes=axes,
    )
    q_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    k_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=q_norm,
        k_norm=k_norm,
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128, device=device, dtype=torch.bfloat16)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128, device=device, dtype=torch.bfloat16)),
        ),
    )
    qkv_out = q_heads * 512 + 2 * kv_heads * 256
    weights = {
        "qkv_proj": torch.randn((qkv_out, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
        "indexer.index_qk_proj": torch.randn((640, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
        "o_proj": torch.randn((hidden_size, q_heads * 256), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
    }
    return module, weights, source, scratch, state, metadata, rotary


@CUDA
@pytest.mark.parametrize(
    "tokens,batch,lsb_bits,position_axes,single_token,cache_only",
    [
        (4, 4, 4, 1, True, False),   # hero fused decode, non-contiguous rope_positions[:, :1]
        (4, 4, 4, 1, False, False),  # tokens == batch with verification width > 1
        (64, 1, 2, 3, False, False), # int4 / 2+2b prefill with 3-axis MRoPE
        (64, 1, 4, 1, False, True),  # cache_only prefill with IsoIndex
    ],
)
@torch.no_grad()
def test_isoindex_prepared_attention_functional_rebind_and_benchmark_cuda(
    tmp_path, tokens, batch, lsb_bits, position_axes, single_token, cache_only
):
    """Real PreparedAttention + b12x.attention.isoindex plans execute, rebind, and benchmark on SM120."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tensor_metadata import NumericStorage
    from hyperflare_recipes.fixtures import qsa as qsa_fixtures
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
    from hyperflare_recipes.recipes.qwen38.attention_overlap import FunctionalQSA
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    gauges_path = tmp_path / f"iso_gauges_{lsb_bits}_{position_axes}.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)

    numeric = NumericStorage()
    with numeric:
        sidecar = IsoIndexSidecar.load(
            lsb_bits=lsb_bits,
            z_param=1.0,
            device=device,
            qsa_layers=(3,),
            gauges_path=gauges_path,
        )
    # Every persisted gauge and lookup table tensor must be recorded in NumericStorage.
    recorded = numeric.ranges()
    for tensor in (
        sidecar.tables.lut,
        sidecar.tables.sub_thresh,
        sidecar.layers[3].mu_k_nope,
        sidecar.layers[3].gq_rope,
        sidecar.layers[3].gk_rope,
        sidecar.layers[3].GQ_nope,
        sidecar.layers[3].GK_nope,
        sidecar.layers[3].rad128,
    ):
        start, end = tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes
        assert any(lo <= start and end <= hi for lo, hi in recorded), (
            f"sidecar tensor {tuple(tensor.shape)} missing from NumericStorage"
        )

    context = 1024
    pages = 8
    slots = batch + 2
    module, weights, source, scratch, state, metadata, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=slots,
        lsb_bits=lsb_bits,
        position_axes=position_axes,
    )
    arena = ScratchArena(device, overlap=False)
    session = preparation_session(
        device=device,
        checkpoint="test-qwen4-isoindex",
        compile_workers=1,
        autotune_effort="off",
    )
    session.__enter__()
    try:
        attn = PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=session,
            name="test_iso_attn",
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=pages * 2,
            cache_only=cache_only,
            isoindex_gauge=sidecar.layers[3],
            isoindex_tables=sidecar.tables,
            isoindex_z=1.0,
            single_token_per_request=single_token,
        )
        assert attn.plan.query.single_token_per_request is single_token
        assert attn.plan.query.position_axes == position_axes
        assert attn.plan.query.lsb_bits == lsb_bits
        if cache_only:
            assert attn.plan.query.score_workspace_bytes == 1
            assert attn.plan.override is not None
            assert session._recorded_requests["test_iso_attn.isoindex"].benchmark_call is None
        else:
            assert session._recorded_requests["test_iso_attn.isoindex"].benchmark_call is not None

        from hyperflare_recipes.recipes.qwen38.isoindex import unpack_isoindex_binding_kwargs

        bench_binding_src = unpack_isoindex_binding_kwargs(attn.binding_kwargs, lsb_bits)
        bench_dynamic_src = attn.dynamic()

        attn.functional(session=session)
        assert attn.functional_qsa is not None
        assert "iso_request_ids" in attn.functional_qsa.dynamic_fields
        session.register_scratch(arena)
        session.tune(show_progress=False)

        # Populate valid metadata for active rows + sentinel tail.
        active = min(2, batch) if tokens == batch else 1
        live_tokens = active if tokens == batch else 36
        metadata.main_block_table.fill_(-1)
        metadata.compressed_block_table.fill_(-1)
        for r in range(active):
            metadata.main_block_table[r, :2].copy_(torch.tensor([2 * r, 2 * r + 1], dtype=torch.int32, device=device))
            metadata.compressed_block_table[r, :2].copy_(torch.tensor([2 * r, 2 * r + 1], dtype=torch.int32, device=device))
        metadata.raw_state_slot_ids.fill_(-1)
        metadata.raw_state_slot_ids[:active].copy_(torch.arange(1, active + 1, dtype=torch.int64, device=device))
        metadata.request_ids.fill_(-1)
        metadata.query_positions.fill_(-1)
        metadata.rope_positions.fill_(-1)
        metadata.slot_mapping.fill_(-1)
        metadata.sequence_lengths.zero_()
        metadata.query_start_loc.zero_()
        metadata.num_accepted_tokens.zero_()
        metadata.is_prefilling.zero_()
        if tokens == batch:
            for r in range(active):
                metadata.request_ids[r] = r
                metadata.query_positions[r] = 4
                metadata.rope_positions[r].fill_(4)
                metadata.slot_mapping[r] = (2 * r) * 128 + 4
                metadata.sequence_lengths[r] = 5
                metadata.num_accepted_tokens[r] = 1
            metadata.query_start_loc[: active + 1].copy_(torch.arange(active + 1, dtype=torch.int32, device=device))
            metadata.query_start_loc[active + 1 :].fill_(active)
        else:
            metadata.request_ids[:live_tokens].zero_()
            pos = torch.arange(live_tokens, dtype=torch.int64, device=device)
            metadata.query_positions[:live_tokens].copy_(pos)
            metadata.rope_positions[:live_tokens].copy_(pos[:, None].expand(live_tokens, 3))
            metadata.slot_mapping[:live_tokens].copy_(pos)
            metadata.sequence_lengths[0] = live_tokens
            metadata.query_start_loc[1:].fill_(live_tokens)
            metadata.num_accepted_tokens[0] = 1
            metadata.is_prefilling[0] = True
        metadata.iso_request_ids.fill_(batch)
        metadata.iso_request_ids[:live_tokens].copy_(metadata.request_ids[:live_tokens])
        metadata.iso_query_positions.zero_()
        metadata.iso_query_positions[:live_tokens].copy_(metadata.query_positions[:live_tokens])
        metadata.iso_sequence_lengths.zero_()
        metadata.iso_sequence_lengths[:batch].copy_(metadata.sequence_lengths)
        metadata.iso_raw_state_slot_ids.fill_(-1)
        metadata.iso_raw_state_slot_ids[:batch].copy_(metadata.raw_state_slot_ids)

        # 1. Execute functional PreparedAttention path (invokes FunctionalQSA + fused KV write + IsoIndex).
        out = attn(source, metadata)
        torch.cuda.synchronize(device)
        if not cache_only:
            assert out.shape == (tokens, 256)
            assert torch.isfinite(out[:live_tokens]).all()

        # 2. Rebind resized page pools and execute again (also tests post-functional rebind path).
        resized_state = state.resize_pages_for_preparation(pages * 2)
        attn.rebind_pages_for_preparation(resized_state)
        assert attn.state is resized_state
        assert attn.constants["isoindex_msb"] is resized_state.isoindex_msb
        out_rebound = attn(source, metadata)
        torch.cuda.synchronize(device)
        if not cache_only:
            assert torch.isfinite(out_rebound[:live_tokens]).all()

        # 3. Exercise QSABenchmarkInputs against the real materialized IsoIndex plan.
        if not cache_only:
            from b12x.preparation.types import require_prepared

            materialized = require_prepared(attn.plan, "attention.isoindex")
            bench_factory = qsa_fixtures.input_factory(
                materialized.caps,
                bench_binding_src,
                bench_dynamic_src,
            )
            bench_call = qsa_fixtures.benchmark_call(
                materialized, inputs=bench_factory, workspace=arena
            )
            bench_call.produce()
            bench_call.run()
            torch.cuda.synchronize(device)
    finally:
        session.close()


@CUDA
@torch.no_grad()
def test_isoindex_sharded_qsa_row_mode_cuda(tmp_path, monkeypatch):
    """PreparedShardedQSA(mode='row', is_isoindex=True) runs cache_only, select, rebind, and attend on SM120."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from types import SimpleNamespace
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    class _StubAllGather:
        def __init__(self, send_ex, gathered_ex, **_kw):
            self.send_shape = tuple(send_ex.shape)
            self.gathered_shape = tuple(gathered_ex.shape)

        def functional(self, *, session):
            del session
            return self

        def __call__(self, send, *, dependencies=()):
            del dependencies
            return torch.cat((send, send), dim=1)

    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", _StubAllGather)

    gauges_path = tmp_path / "iso_sharded_row.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device=device, qsa_layers=(3,), gauges_path=gauges_path
    )

    tokens, batch, context, pages = 64, 1, 1024, 8
    module, weights, source, scratch, state, metadata, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=3,
        lsb_bits=4,
        position_axes=1,
        q_heads=8,
        kv_heads=1,
        hidden_size=256,
    )
    arena = ScratchArena(device, overlap=False)
    session = preparation_session(
        device=device,
        checkpoint="test-qwen4-isoindex-sharded",
        compile_workers=1,
        autotune_effort="off",
    )
    session.__enter__()
    try:
        attn = PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=session,
            name="test_iso_row",
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=pages * 2,
            shard=SimpleNamespace(rank=0, world_size=2),
            qsa_gather_runtime=SimpleNamespace(),
            qsa_shard_mode="row",
            isoindex_gauge=sidecar.layers[3],
            isoindex_tables=sidecar.tables,
            isoindex_z=1.0,
            single_token_per_request=False,
        )
        assert attn.sharded is not None
        assert attn.sharded.is_isoindex is True
        assert attn.sharded.mode == "row"
        assert attn.sharded.local_rows == 32

        attn.functional(session=session)
        session.register_scratch(arena)
        session.tune(show_progress=False)

        # Populate a 48-token active prefill chunk + 16 sentinel tail rows.
        live_tokens = 48
        metadata.main_block_table.fill_(-1)
        metadata.compressed_block_table.fill_(-1)
        metadata.main_block_table[0, :2].copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
        metadata.compressed_block_table[0, :2].copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
        metadata.raw_state_slot_ids[0] = 1
        pos = torch.arange(live_tokens, dtype=torch.int64, device=device)
        metadata.request_ids.fill_(-1)
        metadata.request_ids[:live_tokens].zero_()
        metadata.query_positions.fill_(-1)
        metadata.query_positions[:live_tokens].copy_(pos)
        metadata.rope_positions.fill_(-1)
        metadata.rope_positions[:live_tokens].copy_(pos[:, None].expand(live_tokens, 3))
        metadata.slot_mapping.fill_(-1)
        metadata.slot_mapping[:live_tokens].copy_(pos)
        metadata.sequence_lengths[0] = live_tokens
        metadata.query_start_loc.copy_(torch.tensor([0, live_tokens], dtype=torch.int32, device=device))
        metadata.num_accepted_tokens[0] = 1
        metadata.is_prefilling[0] = True
        metadata.iso_request_ids.fill_(batch)
        metadata.iso_request_ids[:live_tokens].zero_()
        metadata.iso_query_positions.zero_()
        metadata.iso_query_positions[:live_tokens].copy_(pos)
        metadata.iso_sequence_lengths.copy_(torch.tensor([live_tokens, 0], dtype=torch.int32, device=device))
        metadata.iso_raw_state_slot_ids.copy_(torch.tensor([1, -1], dtype=torch.int64, device=device))

        # Rebind resized page pools post-functional, then run eager and CUDA-graph replayed row sharding.
        resized = state.resize_pages_for_preparation(pages * 2)
        attn.rebind_pages_for_preparation(resized)
        assert attn.constants["isoindex_msb"] is resized.isoindex_msb

        out_buf = torch.empty((tokens, 256), dtype=torch.bfloat16, device=device)

        def run_sharded():
            out_buf.copy_(attn(source, metadata))

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run_sharded()
        stream.synchronize()
        assert torch.isfinite(out_buf[:live_tokens]).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run_sharded()
        try:
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            assert torch.isfinite(out_buf[:live_tokens]).all()
        finally:
            graph.reset()
    finally:
        session.close()


@CUDA
@torch.no_grad()
def test_isoindex_concurrent_attention_overlap_cuda_graph(tmp_path):
    """ConcurrentAttention (ScratchArena overlap=True + MXFP8 projections) executes IsoIndex under CUDA graphs."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from b12x.gemm.blockscaled import pack_weight
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    gauges_path = tmp_path / "iso_concurrent.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device=device, qsa_layers=(3,), gauges_path=gauges_path
    )

    tokens, batch, context, pages = 4, 4, 1024, 8
    module, bf16_weights, source, scratch, state, metadata, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=batch + 2,
        lsb_bits=4,
        position_axes=1,
        q_heads=16,
        kv_heads=2,
        hidden_size=256,
    )

    def _pack_mxfp8(tensor: torch.Tensor):
        m, k = tensor.shape
        vals = (tensor.float().clamp(-2.0, 2.0)).to(torch.float8_e4m3fn).contiguous()
        scales = torch.full((m, k // 32), 127, dtype=torch.uint8, device=device)
        return pack_weight(vals, scales, recipe="mxfp8")

    mx_weights = {
        "qkv_proj": _pack_mxfp8(bf16_weights["qkv_proj"]),
        "indexer.index_qk_proj": _pack_mxfp8(bf16_weights["indexer.index_qk_proj"]),
        "o_proj": bf16_weights["o_proj"],
    }

    arena = ScratchArena(device, overlap=True)
    session = preparation_session(
        device=device,
        checkpoint="test-qwen4-isoindex-concurrent",
        compile_workers=1,
        autotune_effort="off",
    )
    session.__enter__()
    try:
        attn = PreparedAttention(
            module,
            mx_weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=session,
            name="test_iso_concurrent",
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=pages * 2,
            isoindex_gauge=sidecar.layers[3],
            isoindex_tables=sidecar.tables,
            isoindex_z=1.0,
            single_token_per_request=True,
        )
        assert attn.concurrent is not None
        assert attn.concurrent.is_isoindex is True
        assert attn.isoindex_single_token is True

        attn.functional(session=session)
        session.register_scratch(arena)
        session.tune(show_progress=False)

        resized = state.resize_pages_for_preparation(pages * 2)
        attn.rebind_pages_for_preparation(resized)

        # Two active decode rows + two inactive sentinel rows.
        metadata.main_block_table.fill_(-1)
        metadata.compressed_block_table.fill_(-1)
        for r in range(2):
            metadata.main_block_table[r, :2].copy_(torch.tensor([2 * r, 2 * r + 1], dtype=torch.int32, device=device))
            metadata.compressed_block_table[r, :2].copy_(torch.tensor([2 * r, 2 * r + 1], dtype=torch.int32, device=device))
        metadata.raw_state_slot_ids.fill_(-1)
        metadata.raw_state_slot_ids[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        metadata.request_ids.copy_(torch.tensor([0, 1, -1, -1], dtype=torch.int64, device=device))
        metadata.query_positions.copy_(torch.tensor([4, 8, -1, -1], dtype=torch.int64, device=device))
        metadata.rope_positions.fill_(-1)
        metadata.rope_positions[0].fill_(4)
        metadata.rope_positions[1].fill_(8)
        metadata.slot_mapping.copy_(torch.tensor([4, 2 * 128 + 8, -1, -1], dtype=torch.int64, device=device))
        metadata.sequence_lengths.copy_(torch.tensor([5, 9, 0, 0], dtype=torch.int32, device=device))
        metadata.query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device))
        metadata.num_accepted_tokens.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
        metadata.is_prefilling.zero_()
        metadata.iso_request_ids.copy_(torch.tensor([0, 1, batch, batch], dtype=torch.int64, device=device))
        metadata.iso_query_positions.copy_(torch.tensor([4, 8, 0, 0], dtype=torch.int64, device=device))
        metadata.iso_sequence_lengths.copy_(torch.tensor([5, 9, 0, 0, 0], dtype=torch.int32, device=device))
        metadata.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1, -1, -1], dtype=torch.int64, device=device))

        out_buf = torch.empty((tokens, 256), dtype=torch.bfloat16, device=device)

        def run_concurrent():
            out_buf.copy_(attn(source, metadata))

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run_concurrent()
        stream.synchronize()
        assert torch.isfinite(out_buf[:2]).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run_concurrent()
        try:
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            assert torch.isfinite(out_buf[:2]).all()
            assert (out_buf[2:] == 0).all()
        finally:
            graph.reset()
    finally:
        session.close()


@CUDA
@torch.no_grad()
def test_dflash_prepared_target_state_isoindex_128_pages_and_sentinels_cuda_graph():
    """dflash.PreparedTargetState builds 128-token slots and IsoIndex sentinels on CUDA and under graph replay."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState
    except ImportError as exc:
        pytest.skip(f"requires dflash ({exc})")

    from types import SimpleNamespace

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    rows, width = 2, 3
    tokens = rows * width
    requests = DeviceRequestState.allocate(device, capacity=4)
    inputs = DecoderInputs.allocate(device, context=512, tokens=tokens, capacity=4, vision=False, page_size=128)
    inputs.row_slot_ids[:rows].copy_(torch.tensor([1, 3], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([5, 6], dtype=torch.int64, device=device))
    inputs.live_rows.fill_(rows)
    rope_delta = torch.tensor([[0], [10], [20], [30]], dtype=torch.int64, device=device)
    pool = SimpleNamespace(
        layout=SimpleNamespace(page_size=128, isoindex_lsb_bits=4),
        reserved_region=lambda name: rope_delta if name == "rope_delta" else None,
    )
    owner = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        pool=pool,
        context=512,
        previous_accepted=torch.ones(4, dtype=torch.int32, device=device),
    )
    page_table = torch.tensor([[7, 9, 11, 13], [2, 4, 6, 8]], dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        token_ids=torch.tensor([10, 11, 12, 0, 0, 0], dtype=torch.int64, device=device),
        starts=torch.tensor([126, 0], dtype=torch.int64, device=device),
        lengths=torch.tensor([3, 0], dtype=torch.int32, device=device),
        requests=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device=device),
        positions=torch.tensor([126, 127, 128, -1, -1, -1], dtype=torch.int64, device=device),
        state_rows=torch.tensor([2, 0], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int32, device=device),
        live_counts=torch.tensor([3, 1], dtype=torch.int32, device=device),
        page_table=page_table,
        max_query_tokens=width,
        sample_indices=torch.arange(tokens, dtype=torch.int64, device=device),
    )
    target_state = PreparedTargetState(owner, meta)
    assert target_state.page_size == 128
    assert target_state.has_isoindex is True
    target_state.functional()

    out_req = torch.empty((tokens,), dtype=torch.int64, device=device)
    out_iso_req = torch.empty((tokens,), dtype=torch.int64, device=device)
    out_iso_pos = torch.empty((tokens,), dtype=torch.int64, device=device)
    out_iso_seq = torch.empty((rows + 1,), dtype=torch.int32, device=device)
    out_iso_raw = torch.empty((rows + 1,), dtype=torch.int64, device=device)
    out_slots = torch.empty((tokens,), dtype=torch.int64, device=device)
    out_rope = torch.empty((tokens, 3), dtype=torch.int64, device=device)

    def run_target():
        rt = target_state.begin_runtime(meta)
        out_req.copy_(rt.qsa.request_ids)
        out_iso_req.copy_(rt.qsa.iso_request_ids)
        out_iso_pos.copy_(rt.qsa.iso_query_positions)
        out_iso_seq.copy_(rt.qsa.iso_sequence_lengths)
        out_iso_raw.copy_(rt.qsa.iso_raw_state_slot_ids)
        out_slots.copy_(rt.qsa.slot_mapping)
        out_rope.copy_(rt.qsa.rope_positions)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run_target()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run_target()
    try:
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    finally:
        graph.reset()

    assert out_req.tolist() == [0, 0, 0, -1, -1, -1]
    assert out_iso_req.tolist() == [0, 0, 0, 2, 2, 2]
    assert out_iso_pos.tolist() == [126, 127, 128, 0, 0, 0]
    assert out_iso_seq.tolist() == [129, 0, 0]
    assert out_iso_raw.tolist() == [2, -1, -1]
    assert out_slots.tolist() == [
        7 * 128 + 126,
        7 * 128 + 127,
        9 * 128 + 0,
        -1,
        -1,
        -1,
    ]
    assert out_rope[:, 0].tolist() == [146, 147, 148, -1, -1, -1]

    # Explicit rotary_positions overrides rope_delta cleanly.
    meta_rot = SimpleNamespace(
        **{
            **meta.__dict__,
            "rotary_positions": torch.arange(tokens, dtype=torch.int64, device=device)[:, None].expand(tokens, 3),
        }
    )
    rt_rot = target_state.begin_runtime(meta_rot)
    assert rt_rot.qsa.rope_positions[:, 0].tolist() == [0, 1, 2, -1, -1, -1]


@CUDA
@torch.no_grad()
def test_isoindex_prepared_maintenance_and_checkpoint_caches_cuda_graph():
    """Production PreparedMaintenance and PreparedCheckpointCaches preserve IsoIndex + MTP draft state."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    from types import SimpleNamespace
    from ignition.components.sampling import AdmissionBuffers
    from tests.components.completion_support import completion_outputs
    from hyperflare_recipes.recipes.qwen38.attention import QSAState
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexQSAState
    from hyperflare_recipes.recipes.qwen38.maintenance import PreparedMaintenance
    from hyperflare_recipes.recipes.qwen38.state import StateTransferMetadata

    pool = HybridStatePool.allocate(
        7,
        device,
        speculative_tokens=7,
        world_size=1,
        geometry=G,
        page_size=128,
        position_axes=1,
        isoindex_lsb_bits=4,
    )
    requests = DeviceRequestState.allocate(
        device,
        vocab_size=128,
        consumed_tokens=pool.consumed_tokens[1:5, 0],
        ple_history=pool.ple_history[1:5],
    )
    target_qsa = tuple(
        IsoIndexQSAState.allocate(
            pages=4, slots=5, device=device, lsb_bits=4, page_size=128, position_axes=1, draft_tokens=7
        )
        for _ in G.qsa_layers
    )
    draft_qsa = QSAState.allocate(pages=4, slots=5, device=device, page_size=128, draft_tokens=7)
    draft_tables = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.int32, device=device)
    previous_accepted = torch.ones(4, dtype=torch.int32, device=device)
    spec_stub = SimpleNamespace(
        cache={G.mtp_layer_idx: draft_qsa},
        draft_tables=draft_tables,
        previous_accepted=previous_accepted,
    )
    metadata = StateTransferMetadata.allocate(4, device)
    admissions = AdmissionBuffers.allocate(device, vocab_size=128)
    inputs = SimpleNamespace(
        request_state_rows=torch.arange(1, 5, device=device)[:, None].expand(4, 8).contiguous(),
        row_slot_ids=torch.full((4,), -1, dtype=torch.int32, device=device),
        row_generations=torch.zeros(4, dtype=torch.int64, device=device),
        live_rows=torch.zeros(1, dtype=torch.int32, device=device),
        page_tables=torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.int32, device=device),
    )
    records = torch.full((2, 4, 32), -22, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    common = (requests, pool, metadata, completion_outputs(records), frame, sequence)

    init_op = PreparedMaintenance(
        "init", *common, admission_buffers=admissions, forward_inputs=inputs,
        qsa_states=target_qsa, speculation=spec_stub,
    )
    restore_op = PreparedMaintenance(
        "restore", *common, admission_buffers=admissions, forward_inputs=inputs,
        qsa_states=target_qsa, speculation=spec_stub,
    )
    snapshot_op = PreparedMaintenance(
        "snapshot", *common, forward_inputs=inputs,
        qsa_states=target_qsa, speculation=spec_stub,
    )
    graphs = {}
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    for op in (init_op, restore_op, snapshot_op):
        op.prepare()
        with torch.cuda.stream(stream):
            op()
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            op()
        graphs[op.mode] = g

    try:
        # 1. Admit slot 2 and initialize live row 3 (clearing IsoIndex + draft raw state).
        for st in target_qsa:
            st.raw_logical_positions[3].fill_(77)
            st.raw_rope_positions[3].fill_(88)
            st.raw_interval_start_positions[3] = 55
        draft_qsa.raw_logical_positions[3].fill_(77)
        admissions.stage(0, 2, RequestAdmission(10, 42, eos_token_ids=()), [i % 128 for i in range(129)])
        admissions.admission_count.fill_(1)
        metadata.request_slots[0] = 2
        metadata.source_slots[0] = 3
        metadata.destination_slots[0] = 3
        metadata.operation[0] = 1
        metadata.qsa_slots[0] = 3
        metadata.accepted_tokens[0] = 1
        metadata.expected_consumed[0] = 0
        metadata.num_ops.fill_(1)

        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graphs["init"].replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
        assert target_qsa[0].raw_logical_positions[3].eq(-1).all()
        assert target_qsa[0].raw_rope_positions[3].eq(-1).all()
        assert draft_qsa.raw_logical_positions[3].eq(-1).all()

        # 2. Populate partial page 1 (endpoint 129 -> page 1) on target IsoIndex planes + draft QSA,
        # snapshot row 3 -> row 5, mutate live buffers, and restore row 5 -> slot 1 (row 2).
        endpoint = 129
        pool.consumed_tokens[3] = endpoint
        requests.consumed_tokens[2] = endpoint
        target_qsa[0].isoindex_msb[1].fill_(0x3C)
        target_qsa[0].isoindex_lsb[1].fill_(0x5A)
        target_qsa[0].isoindex_scale[1].fill_(2.5)
        target_qsa[0].raw_logical_positions[3, 0] = 128
        target_qsa[0].raw_rope_positions[3, 0, 0] = 128
        draft_qsa.compressed_k_cache[0].fill_(1.25)

        inputs.row_slot_ids[0] = 2
        inputs.row_generations[0] = 10
        inputs.live_rows.fill_(1)
        metadata.request_slots[0] = 2
        metadata.source_slots[0] = 3
        metadata.destination_slots[0] = 5
        metadata.operation[0] = 0
        metadata.qsa_slots[0] = -1
        metadata.accepted_tokens[0] = 0
        metadata.expected_consumed[0] = endpoint
        sequence.fill_(2)
        graphs["snapshot"].replay()
        torch.cuda.synchronize(device)
        assert metadata.errors[0].item() == 0

        # Restore snapshot row 5 into slot 1 (row 2) using distinct physical pages [2, 3].
        inputs.page_tables[1].copy_(torch.tensor([2, 3, 0, 1], dtype=torch.int32, device=device))
        draft_tables[1].copy_(torch.tensor([2, 3, 0, 1], dtype=torch.int32, device=device))
        target_qsa[0].isoindex_msb[3].zero_()
        target_qsa[0].isoindex_lsb[3].zero_()
        target_qsa[0].isoindex_scale[3].zero_()
        draft_qsa.compressed_k_cache[2].zero_()

        admissions.stage(0, 1, RequestAdmission(20, 99, eos_token_ids=()), [i % 128 for i in range(endpoint)])
        admissions.admission_count.fill_(1)
        metadata.request_slots[0] = 1
        metadata.source_slots[0] = 5
        metadata.destination_slots[0] = 2
        metadata.operation[0] = 0
        metadata.qsa_slots[0] = 2
        metadata.accepted_tokens[0] = 1
        metadata.expected_consumed[0] = endpoint
        sequence.fill_(3)

        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graphs["restore"].replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
        assert metadata.errors[0].item() == 0
        assert target_qsa[0].isoindex_msb[3].eq(0x3C).all()
        assert target_qsa[0].isoindex_lsb[3].eq(0x5A).all()
        assert target_qsa[0].isoindex_scale[3].eq(2.5).all()
        assert target_qsa[0].raw_logical_positions[2, 0].item() == 128
        assert target_qsa[0].raw_rope_positions[2, 0, 0].item() == 128
        assert target_qsa[0].raw_interval_start_positions[2].item() == endpoint - 1
        assert draft_qsa.compressed_k_cache[2].eq(1.25).all()
    finally:
        for g in graphs.values():
            g.reset()


@CUDA
@torch.no_grad()
def test_isoindex_calibration_transient_context_real_core_storage_cuda(tmp_path):
    """_calibration_transient_context keeps throwaway calibration tensors out of CoreStorage._persistent_arena."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    from types import SimpleNamespace
    from b12x._lib import device_constants as dc
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.persistent import persistent_copy, persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        normalization_gain,
        packed_down_projection,
    )
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.isoindex_calibration import (
        _calibration_transient_context,
        _prewarm_calibration_persistent_weights,
    )
    from hyperflare_recipes.recipes.qwen38.ple import _ple_norm_gains

    gauges_path = tmp_path / "core_storage_iso.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)

    class _FakeMixer(torch.nn.Module):
        def __init__(self, dev):
            super().__init__()
            self.hidden_size = G.hidden_size
            self.hc_norm = torch.nn.Module()
            self.hc_norm.weight = torch.nn.Parameter(
                torch.zeros(4 * G.hidden_size, dtype=torch.bfloat16, device=dev), requires_grad=False
            )
            self.input_mix_weight_down = torch.nn.Module()
            self.input_mix_weight_down.weight = torch.nn.Parameter(
                torch.zeros((G.hc_lowrank, 4 * G.hidden_size), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
            self.block_inject_weight = torch.nn.Module()
            self.block_inject_weight.weight = torch.nn.Parameter(
                torch.zeros((4, 4 * G.hidden_size), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )

    class _FakePLE(torch.nn.Module):
        def __init__(self, dev):
            super().__init__()
            for name in ("norm_key", "norm_query", "norm_conv"):
                sub = torch.nn.Module()
                sub.weight = torch.nn.Parameter(
                    torch.zeros(4 * G.hidden_size, dtype=torch.bfloat16, device=dev),
                    requires_grad=False,
                )
                setattr(self, name, sub)

    storage = CoreStorage(device=0)
    try:
        with storage:
            baseline_tensor = persistent_empty((64,), torch.float32, device)
            baseline_tensor.fill_(1.0)
            used_baseline = storage._persistent_arena.used

            mixer0 = _FakeMixer(device)
            mixer1 = _FakeMixer(device)
            ple_mod = _FakePLE(device)
            fake_weights = SimpleNamespace(
                geometry=G,
                tree=SimpleNamespace(
                    model=SimpleNamespace(
                        language_model=SimpleNamespace(
                            layers=[
                                SimpleNamespace(attn_hyper_connection=mixer0, mlp_hyper_connection=None),
                                SimpleNamespace(
                                    attn_hyper_connection=mixer1, mlp_hyper_connection=None, ple=ple_mod
                                ),
                            ],
                            hyper_connection_mixer=None,
                        )
                    )
                ),
            )
            # Pre-materializing lazy weight-tree caches before calibration places them in
            # CoreStorage._persistent_arena instead of pinning them in CoreStorage.transient().
            _prewarm_calibration_persistent_weights(
                fake_weights,
                cal_chunk=4096,
                shard_hyperconnections=False,
                force_dense_a16=False,
                world_size=1,
                device=device,
            )
            used_before = storage._persistent_arena.used
            assert used_before > used_baseline
            numeric_before = len(storage.numeric_storage.entries)
            const_before = len(storage._device_constant_scope)
            assert hasattr(mixer0, "_flare_norm_gain")
            assert hasattr(mixer0, "packed_down_injection")
            assert hasattr(ple_mod, "_flare_ple_norm_gains")

            # Simulate throwaway calibration decoder allocations and weight-tree cache hits inside
            # _calibration_transient_context.
            with _calibration_transient_context(storage, device):
                assert normalization_gain(mixer0) is mixer0._flare_norm_gain
                assert packed_down_projection(mixer0) is mixer0.packed_down_injection
                assert _ple_norm_gains(ple_mod) is ple_mod._flare_ple_norm_gains
                cal_weight = persistent_copy(torch.ones((1024,), dtype=torch.bfloat16, device=device))
                record_numeric_tensor(cal_weight)
                cal_const = dc.get_device_constant(
                    "isoindex_cal_real_core_storage_probe",
                    device,
                    lambda dev, alloc: alloc((256,), dtype=torch.float32).fill_(3.0),
                )
                assert cal_const.device == device
                del cal_weight, cal_const

            # CoreStorage._persistent_arena, numeric_storage, and device_constant_scope must be unchanged,
            # and CoreStorage.transient() must have exited cleanly with zero pinned transient blocks.
            assert storage._persistent_arena.used == used_before
            assert len(storage.numeric_storage.entries) == numeric_before
            assert len(storage._device_constant_scope) == const_before

            # Real IsoIndexSidecar.load outside calibration DOES allocate in persistent_arena
            # and DOES register its tensors in numeric_storage.
            sidecar = IsoIndexSidecar.load(
                lsb_bits=4,
                z_param=1.0,
                device=device,
                qsa_layers=(3,),
                gauges_path=gauges_path,
            )
            assert storage._persistent_arena.used > used_before
            assert len(storage.numeric_storage.entries) > numeric_before
            del sidecar, baseline_tensor, fake_weights, mixer0, mixer1, ple_mod
    finally:
        storage.close()


@CUDA
@torch.no_grad()
def test_qsa_calibration_observer_requires_non_cache_only_attention_cuda():
    """PreparedAttention invokes _calibration_observer only when cache_only=False, producing finite gauge moments."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention, QSAMetadata, QSAState
    from hyperflare_recipes.recipes.qwen38.isoindex_calibration import (
        apply_index_query_norm_rope,
        select_strided_query_indices,
    )
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    tokens, batch, context, pages = 64, 1, 256, 4
    module, bf16_weights, source, scratch, _, _, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=batch + 2,
        lsb_bits=4,
        position_axes=3,
        q_heads=16,
        kv_heads=2,
        hidden_size=256,
    )
    cal_state = QSAState.allocate(
        pages=pages, slots=batch + 2, device=device, page_size=64, draft_tokens=0, kv_heads=2
    )

    for cache_only in (True, False):
        metadata = QSAMetadata.allocate(
            tokens=tokens, batch=batch, context=context, device=device, page_size=64, isoindex=False
        )
        arena = ScratchArena(device, overlap=False)
        session = preparation_session(
            device=device,
            checkpoint=f"test-qwen4-cal-obs-{int(cache_only)}",
            compile_workers=1,
            autotune_effort="off",
        )
        session.__enter__()
        try:
            attn = PreparedAttention(
                module,
                bf16_weights,
                source,
                scratch,
                cal_state,
                metadata,
                rotary,
                session=session,
                name=f"cal_layer39_co{int(cache_only)}",
                workspace=arena,
                projection_workspace=arena,
                max_cache_pages=pages,
                cache_only=cache_only,
            )
            attn.functional(session=session)
            session.register_scratch(arena)
            session.tune(show_progress=False)

            captured: list[torch.Tensor] = []

            def _observer(index_query: torch.Tensor, _meta) -> None:
                rel = select_strided_query_indices(0, tokens, q_min_pos=0, q_stride=4)
                idx = torch.tensor(rel, dtype=torch.long, device=index_query.device)
                captured.append(
                    apply_index_query_norm_rope(
                        index_query.index_select(0, idx),
                        idx,
                        module.indexer.q_layernorm.weight.detach(),
                        rotary.cos,
                        rotary.sin,
                        rms_norm_eps=float(module.config.rms_norm_eps),
                    )
                )

            attn._calibration_observer = _observer
            metadata.main_block_table.fill_(-1)
            metadata.compressed_block_table.fill_(-1)
            metadata.main_block_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
            metadata.compressed_block_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
            metadata.raw_state_slot_ids[0] = 0
            pos = torch.arange(tokens, dtype=torch.int64, device=device)
            metadata.request_ids.zero_()
            metadata.query_positions.copy_(pos)
            metadata.rope_positions.copy_(pos[:, None].expand(tokens, 3))
            metadata.slot_mapping.copy_(pos)
            metadata.sequence_lengths[0] = tokens
            metadata.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32, device=device))
            metadata.num_accepted_tokens[0] = 1
            metadata.is_prefilling[0] = True

            attn(source, metadata)
            torch.cuda.synchronize(device)
            if cache_only:
                assert captured == []
            else:
                assert len(captured) == 1
                q_cal = captured[0]
                k_comp = cal_state.compressed_k_cache[:1].reshape(-1, 128)[: tokens // 4]
                moments = b12x_isoindex.compute_gauge_moments(q_cal, k_comp)
                assert moments.n_q > 0 and moments.n_k > 0
                assert torch.isfinite(moments.mu_k_nope).all()
        finally:
            session.close()


@CUDA
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("single_token", [False, True])
@torch.no_grad()
def test_isoindex_sharded_qsa_group_mode_cuda(tmp_path, monkeypatch, overlap, single_token):
    """PreparedShardedQSA(mode='group', is_isoindex=True) runs multi-token and single-token fused capture on SM120."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from types import SimpleNamespace
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    class _StubAllGather:
        def __init__(self, send_ex, gathered_ex, **_kw):
            self.send_shape = tuple(send_ex.shape)
            self.gathered_shape = tuple(gathered_ex.shape)

        def functional(self, *, session):
            del session
            return self

        def _empty_peer(self, send):
            peer = torch.empty_like(send)
            peer_i32 = peer.view(torch.int32)
            half = peer_i32.shape[1] // 2
            peer_i32[:, :half].fill_(-2147483648)
            peer_i32[:, half:].fill_(-1)
            return peer

        def __call__(self, send, *, dependencies=()):
            del dependencies
            return torch.cat((send, self._empty_peer(send)), dim=1)

        def run_eager(self, send, gathered):
            cols = send.shape[1]
            gathered[:, :cols].copy_(send)
            gathered[:, cols:].copy_(self._empty_peer(send))

    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", _StubAllGather)

    gauges_path = tmp_path / f"iso_sharded_group_{int(overlap)}_{int(single_token)}.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device=device, qsa_layers=(3,), gauges_path=gauges_path
    )

    tokens, batch, context, pages = (4, 4, 1024, 8) if single_token else (8, 2, 1024, 8)
    module, weights, source, scratch, state, metadata, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=batch + 2,
        lsb_bits=4,
        position_axes=1,
        q_heads=8,
        kv_heads=1,
        hidden_size=256,
    )
    arena = ScratchArena(device, overlap=overlap)
    session = preparation_session(
        device=device,
        checkpoint=f"test-qwen4-isoindex-group-{int(overlap)}-{int(single_token)}",
        compile_workers=1,
        autotune_effort="off",
    )
    session.__enter__()
    try:
        attn = PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=session,
            name=f"test_iso_group_{int(overlap)}_{int(single_token)}",
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=pages * 2,
            shard=SimpleNamespace(rank=0, world_size=2),
            qsa_gather_runtime=SimpleNamespace(),
            qsa_shard_mode="group",
            isoindex_gauge=sidecar.layers[3],
            isoindex_tables=sidecar.tables,
            isoindex_z=1.0,
            single_token_per_request=single_token,
        )
        assert attn.sharded is not None
        assert attn.sharded.is_isoindex is True
        assert attn.sharded.mode == "group"
        assert attn.sharded.overlap is overlap
        assert attn.sharded.group_fused_commit is True
        assert attn.sharded.local_rows == tokens

        attn.functional(session=session)
        session.register_scratch(arena)
        session.tune(show_progress=False)

        metadata.main_block_table.fill_(-1)
        metadata.compressed_block_table.fill_(-1)
        metadata.main_block_table[0, :4].copy_(torch.arange(4, dtype=torch.int32, device=device))
        metadata.compressed_block_table[0, :4].copy_(torch.arange(4, dtype=torch.int32, device=device))
        metadata.main_block_table[1, :4].copy_(torch.arange(4, 8, dtype=torch.int32, device=device))
        metadata.compressed_block_table[1, :4].copy_(torch.arange(4, 8, dtype=torch.int32, device=device))
        metadata.raw_state_slot_ids.fill_(-1)
        metadata.raw_state_slot_ids[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))

        if single_token:
            live_count = 2
            live_req = torch.tensor([0, 1, -1, -1], dtype=torch.int64, device=device)
            live_pos = torch.tensor([3, 5, -1, -1], dtype=torch.int64, device=device)
            metadata.slot_mapping.copy_(torch.tensor([3, 517, -1, -1], dtype=torch.int64, device=device))
            metadata.sequence_lengths.copy_(torch.tensor([4, 6, 0, 0], dtype=torch.int32, device=device))
            metadata.query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device))
            metadata.num_accepted_tokens.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
            metadata.iso_request_ids.copy_(torch.tensor([0, 1, batch, batch], dtype=torch.int64, device=device))
            metadata.iso_query_positions.copy_(torch.tensor([3, 5, 0, 0], dtype=torch.int64, device=device))
            metadata.iso_sequence_lengths.copy_(torch.tensor([4, 6, 0, 0, 0], dtype=torch.int32, device=device))
            metadata.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1, -1, -1], dtype=torch.int64, device=device))
        else:
            live_count = 6
            live_req = torch.tensor([0, 0, 0, 0, 1, 1, -1, -1], dtype=torch.int64, device=device)
            live_pos = torch.tensor([0, 1, 2, 3, 0, 1, -1, -1], dtype=torch.int64, device=device)
            metadata.slot_mapping.copy_(torch.tensor([0, 1, 2, 3, 512, 513, -1, -1], dtype=torch.int64, device=device))
            metadata.sequence_lengths.copy_(torch.tensor([4, 2], dtype=torch.int32, device=device))
            metadata.query_start_loc.copy_(torch.tensor([0, 4, 6], dtype=torch.int32, device=device))
            metadata.num_accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
            metadata.iso_request_ids.copy_(torch.tensor([0, 0, 0, 0, 1, 1, batch, batch], dtype=torch.int64, device=device))
            metadata.iso_query_positions.copy_(torch.tensor([0, 1, 2, 3, 0, 1, 0, 0], dtype=torch.int64, device=device))
            metadata.iso_sequence_lengths.copy_(torch.tensor([4, 2, 0], dtype=torch.int32, device=device))
            metadata.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1], dtype=torch.int64, device=device))
        metadata.request_ids.copy_(live_req)
        metadata.query_positions.copy_(live_pos)
        metadata.rope_positions.fill_(-1)
        metadata.rope_positions[:live_count].copy_(live_pos[:live_count, None].expand(live_count, 3))
        metadata.is_prefilling.zero_()

        resized = state.resize_pages_for_preparation(pages * 2)
        attn.rebind_pages_for_preparation(resized)

        out_buf = torch.empty((tokens, 256), dtype=torch.bfloat16, device=device)

        def run_sharded():
            out_buf.copy_(attn(source, metadata))

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run_sharded()
        stream.synchronize()
        assert torch.isfinite(out_buf[:live_count]).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run_sharded()
        try:
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            assert torch.isfinite(out_buf[:live_count]).all()
        finally:
            graph.reset()
    finally:
        session.close()


@CUDA
@torch.no_grad()
def test_prepare_group_inputs_kernel_bounds_and_sentinels_cuda():
    """_prepare_group_inputs_kernel guards req >= BATCH and pos < 0 while emitting IsoIndex sentinels."""
    import triton
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded

    device = torch.device("cuda:0")
    batch, rows, width, world, page_groups = 4, 8, 8, 2, 32
    half_width = width // world
    full_table = torch.arange(batch * width, dtype=torch.int32, device=device).view(batch, width)
    half_table = torch.full((batch, half_width), -99, dtype=torch.int32, device=device)
    req = torch.tensor([0, 2, -1, batch, 999, 1, -1, -1], dtype=torch.int64, device=device)
    pos = torch.tensor([19, 15, -1, 10, 10, -1, 0, -5], dtype=torch.int64, device=device)
    seq = torch.tensor([24, 20, 16, 0], dtype=torch.int32, device=device)
    rank = torch.tensor([0], dtype=torch.int64, device=device)
    local_pos = torch.full((rows,), -99, dtype=torch.int64, device=device)
    local_seq = torch.full((batch,), -99, dtype=torch.int32, device=device)
    g_elig = torch.full((rows,), -99, dtype=torch.int32, device=device)
    iso_req = torch.full((rows,), -99, dtype=torch.int64, device=device)
    iso_pos = torch.full((rows,), -99, dtype=torch.int64, device=device)
    iso_seq = torch.full((batch + 1,), -99, dtype=torch.int32, device=device)

    block_t = 256
    tiles = triton.cdiv(half_width, block_t)
    qsa_sharded._prepare_group_inputs_kernel[(batch * tiles + 1,)](
        full_table,
        half_table,
        req,
        pos,
        seq,
        rank,
        local_pos,
        local_seq,
        g_elig,
        iso_req,
        iso_pos,
        iso_seq,
        full_table.stride(0),
        half_table.stride(0),
        HALF_WIDTH=half_width,
        TILES=tiles,
        BATCH=batch,
        ROWS=rows,
        BLOCK_T=block_t,
        BLOCK_R=triton.next_power_of_2(rows),
        BLOCK_B=triton.next_power_of_2(batch),
        PAGE_GROUPS=page_groups,
        WORLD=world,
        EMIT_ISO_SENTINELS=True,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert g_elig.tolist() == [5, 4, 0, 0, 0, 0, 0, 0]
    assert local_pos.tolist() == [19, 15, -1, -1, -1, -1, -1, -1]
    assert iso_req.tolist() == [0, 2, batch, batch, batch, batch, batch, batch]
    assert iso_pos.tolist() == [19, 15, 0, 0, 0, 0, 0, 0]
    assert iso_seq.tolist() == [24, 20, 16, 0, 0]


@CUDA
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("single_token", [False, True])
@torch.no_grad()
def test_isoindex_sharded_qsa_parity_unfused_and_multirank_tp2_tp4_cuda(
    tmp_path, monkeypatch, world_size, single_token
):
    """Verify TP2/TP4 multi-rank, overlap, axes=3, and fused-vs-unfused parity for group-split IsoIndex QSA."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from types import SimpleNamespace
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention, QSAMetadata, QSAScratch
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexQSAState, IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    torch.manual_seed(9100 + world_size * 10 + int(single_token))

    # Shared in-process buffer simulating cross-rank AllGather across all world_size ranks.
    gathered_holder: dict[str, torch.Tensor | None] = {"buf": None}

    class _ReplayAllGather:
        def __init__(self, send_ex, gathered_ex, **_kw):
            self.send_shape = tuple(send_ex.shape)
            self.gathered_shape = tuple(gathered_ex.shape)
            self.last_send: torch.Tensor | None = None

        def functional(self, *, session):
            del session
            return self

        def __call__(self, send, *, dependencies=()):
            del dependencies
            self.last_send = send.clone()
            buf = gathered_holder["buf"]
            if buf is None:
                return torch.cat([send] * world_size, dim=1)
            return buf

        def run_eager(self, send, gathered):
            self.last_send = send.clone()
            buf = gathered_holder["buf"]
            if buf is None:
                cols = send.shape[1]
                for r in range(world_size):
                    gathered[:, r * cols : (r + 1) * cols].copy_(send)
            else:
                gathered.copy_(buf)

    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", _ReplayAllGather)

    gauges_path = tmp_path / f"iso_parity_w{world_size}_st{int(single_token)}.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)

    # Context >= 4096 (> 1024 groups > 512 budget) exercises genuine Top-512 cross-rank selection & merge.
    tokens, batch = (4, 4) if single_token else (8, 2)
    pages_per_req = 40  # 40 * 128 = 5120 tokens -> 1280 groups (> 512 budget)
    context = pages_per_req * 128
    total_pages = batch * pages_per_req

    def _clone_state(src):
        return IsoIndexQSAState(
            main_k_cache=src.main_k_cache.clone(),
            main_v_cache=src.main_v_cache.clone(),
            isoindex_msb=src.isoindex_msb.clone(),
            isoindex_lsb=src.isoindex_lsb.clone(),
            isoindex_scale=src.isoindex_scale.clone(),
            raw_k_ring=src.raw_k_ring.clone(),
            raw_logical_positions=src.raw_logical_positions.clone(),
            raw_rope_positions=src.raw_rope_positions.clone(),
            raw_interval_start_positions=src.raw_interval_start_positions.clone(),
            lsb_bits=src.lsb_bits,
        )

    def _assert_state_equal(lhs, rhs):
        for field_name in (
            "isoindex_msb",
            "isoindex_lsb",
            "isoindex_scale",
            "raw_k_ring",
            "raw_logical_positions",
            "raw_rope_positions",
            "raw_interval_start_positions",
        ):
            assert torch.equal(getattr(lhs, field_name), getattr(rhs, field_name)), f"{field_name} mismatch"

    def _populate_metadata(md):
        md.main_block_table.fill_(-1)
        md.compressed_block_table.fill_(-1)
        for b in range(batch):
            pg = torch.arange(b * pages_per_req, (b + 1) * pages_per_req, dtype=torch.int32, device=device)
            md.main_block_table[b, :pages_per_req].copy_(pg)
            md.compressed_block_table[b, :pages_per_req].copy_(pg)
        md.raw_state_slot_ids.fill_(-1)
        md.raw_state_slot_ids[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        if single_token:
            live_count = 2
            # Req 0 closes group 1024 on pos=4099; Req 1 is non-closing at pos=3501.
            p0, p1 = 4099, 3501
            md.request_ids.copy_(torch.tensor([0, 1, -1, -1], dtype=torch.int64, device=device))
            md.query_positions.copy_(torch.tensor([p0, p1, -1, -1], dtype=torch.int64, device=device))
            md.slot_mapping.copy_(torch.tensor([p0, pages_per_req * 128 + p1, -1, -1], dtype=torch.int64, device=device))
            md.sequence_lengths.copy_(torch.tensor([p0 + 1, p1 + 1, 0, 0], dtype=torch.int32, device=device))
            md.query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device))
            md.num_accepted_tokens.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
            md.iso_request_ids.copy_(torch.tensor([0, 1, batch, batch], dtype=torch.int64, device=device))
            md.iso_query_positions.copy_(torch.tensor([p0, p1, 0, 0], dtype=torch.int64, device=device))
            md.iso_sequence_lengths.copy_(torch.tensor([p0 + 1, p1 + 1, 0, 0, 0], dtype=torch.int32, device=device))
            md.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1, -1, -1], dtype=torch.int64, device=device))
        else:
            live_count = 6
            p0_base, p1_base = 4096, 3500
            md.request_ids.copy_(torch.tensor([0, 0, 0, 0, 1, 1, -1, -1], dtype=torch.int64, device=device))
            md.query_positions.copy_(
                torch.tensor([p0_base, p0_base + 1, p0_base + 2, p0_base + 3, p1_base, p1_base + 1, -1, -1], dtype=torch.int64, device=device)
            )
            md.slot_mapping.copy_(
                torch.tensor(
                    [p0_base, p0_base + 1, p0_base + 2, p0_base + 3,
                     pages_per_req * 128 + p1_base, pages_per_req * 128 + p1_base + 1, -1, -1],
                    dtype=torch.int64, device=device,
                )
            )
            md.sequence_lengths.copy_(torch.tensor([p0_base + 4, p1_base + 2], dtype=torch.int32, device=device))
            md.query_start_loc.copy_(torch.tensor([0, 4, 6], dtype=torch.int32, device=device))
            md.num_accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
            md.iso_request_ids.copy_(torch.tensor([0, 0, 0, 0, 1, 1, batch, batch], dtype=torch.int64, device=device))
            md.iso_query_positions.copy_(
                torch.tensor([p0_base, p0_base + 1, p0_base + 2, p0_base + 3, p1_base, p1_base + 1, 0, 0], dtype=torch.int64, device=device)
            )
            md.iso_sequence_lengths.copy_(torch.tensor([p0_base + 4, p1_base + 2, 0], dtype=torch.int32, device=device))
            md.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1], dtype=torch.int64, device=device))
        md.rope_positions.fill_(-1)
        for i in range(live_count):
            p = int(md.query_positions[i].item())
            md.rope_positions[i].copy_(torch.tensor([p, (p // 2) % context, (p // 3) % context], dtype=torch.int64, device=device))
        md.is_prefilling.zero_()
        return live_count

    orig_iso_run = b12x_isoindex.run
    orig_sharded_attn = b12x_isoindex.run_sharded_attention

    def _run_suite(*, position_axes: int, z_param: float, check_unfused_and_overlap: bool):
        sidecar = IsoIndexSidecar.load(
            lsb_bits=4, z_param=z_param, device=device, qsa_layers=(3,), gauges_path=gauges_path
        )
        module, weights, source, _, state_ref, meta_ref, rotary = (
            _make_synthetic_qsa_attention_inputs(
                device,
                tokens=tokens,
                batch=batch,
                context=context,
                pages=total_pages,
                slots=batch + 2,
                lsb_bits=4,
                position_axes=position_axes,
                q_heads=8,
                kv_heads=1,
                hidden_size=256,
            )
        )
        state_ref.main_k_cache.copy_(
            (torch.randn(state_ref.main_k_cache.shape, dtype=torch.float32, device=device) * 0.25).to(
                state_ref.main_k_cache.dtype
            )
        )
        state_ref.main_v_cache.copy_(
            (torch.randn(state_ref.main_v_cache.shape, dtype=torch.float32, device=device) * 0.25).to(
                state_ref.main_v_cache.dtype
            )
        )
        state_ref.isoindex_msb.random_(0, 256)
        state_ref.isoindex_lsb.random_(0, 256)
        state_ref.isoindex_scale.uniform_(0.2, 1.5)
        state_ref.raw_k_ring.copy_(torch.randn_like(state_ref.raw_k_ring) * 0.25)
        state_ref.raw_logical_positions.fill_(-1)
        state_ref.raw_rope_positions.fill_(-1)
        state_ref.raw_interval_start_positions.zero_()
        live_count = _populate_metadata(meta_ref)
        source.normal_(0.0, 0.3)

        def _run_unsharded_ref():
            st_clone = _clone_state(state_ref)
            md_clone = QSAMetadata.allocate(
                tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True
            )
            sc_clone = QSAScratch.allocate(tokens, device, q_heads=8, kv_heads=1, hidden_size=256)
            arena = ScratchArena(device, overlap=False)
            captured_sel: list[torch.Tensor] = []

            def _spy_run(binding, **kw):
                res = orig_iso_run(binding, **kw)
                if not kw.get("cache_only", False):
                    captured_sel.append(binding.selected_positions.clone())
                return res

            session = preparation_session(
                device=device,
                checkpoint=f"iso_ref_w{world_size}_st{int(single_token)}_ax{position_axes}_z{int(z_param)}",
                compile_workers=1,
                autotune_effort="off",
            )
            session.__enter__()
            try:
                attn = PreparedAttention(
                    module, weights, source, sc_clone, st_clone, md_clone, rotary,
                    session=session, name="ref_unsharded",
                    workspace=arena, projection_workspace=arena, max_cache_pages=total_pages,
                    isoindex_gauge=sidecar.layers[3], isoindex_tables=sidecar.tables, isoindex_z=z_param,
                    single_token_per_request=single_token,
                ).functional(session=session)
                session.register_scratch(arena)
                session.tune(show_progress=False)
                _populate_metadata(md_clone)
                with monkeypatch.context() as mp:
                    mp.setattr(b12x_isoindex, "run", _spy_run)
                    out = attn(source, md_clone).clone()
                    torch.cuda.synchronize(device)
                assert len(captured_sel) == 1
                return out, captured_sel[0], st_clone
            finally:
                session.close()

        def _run_multirank_sharded(*, fused: bool, overlap: bool):
            sends = []
            attns = []
            sessions = []
            states = []
            metas = []
            captured_sel: list[torch.Tensor] = []

            def _spy_sharded(binding, **kw):
                captured_sel.append(binding.selected_positions.clone())
                return orig_sharded_attn(binding, **kw)

            try:
                for rank in range(world_size):
                    st_r = _clone_state(state_ref)
                    md_r = QSAMetadata.allocate(
                        tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True
                    )
                    sc_r = QSAScratch.allocate(tokens, device, q_heads=8, kv_heads=1, hidden_size=256)
                    arena = ScratchArena(device, overlap=overlap)
                    sess = preparation_session(
                        device=device,
                        checkpoint=f"iso_shd_w{world_size}_r{rank}_f{int(fused)}_ov{int(overlap)}_ax{position_axes}_st{int(single_token)}_z{int(z_param)}",
                        compile_workers=1,
                        autotune_effort="off",
                    )
                    sess.__enter__()
                    sessions.append(sess)
                    attn = PreparedAttention(
                        module, weights, source, sc_r, st_r, md_r, rotary,
                        session=sess, name=f"shd_r{rank}",
                        workspace=arena, projection_workspace=arena, max_cache_pages=total_pages,
                        shard=SimpleNamespace(rank=rank, world_size=world_size),
                        qsa_gather_runtime=SimpleNamespace(),
                        qsa_shard_mode="group",
                        isoindex_gauge=sidecar.layers[3], isoindex_tables=sidecar.tables, isoindex_z=z_param,
                        single_token_per_request=single_token,
                    )
                    if position_axes == 3:
                        assert attn.sharded.group_fused_commit is False
                    elif not fused:
                        attn.sharded.group_fused_commit = False
                    attn.functional(session=sess)
                    sess.register_scratch(arena)
                    sess.tune(show_progress=False)
                    _populate_metadata(md_r)
                    attns.append(attn)
                    states.append(st_r)
                    metas.append(md_r)

                gathered_holder["buf"] = None
                for rank in range(world_size):
                    attns[rank](source, metas[rank])
                    torch.cuda.synchronize(device)
                    assert attns[rank].sharded.gather.last_send is not None
                    sends.append(attns[rank].sharded.gather.last_send.clone())

                st0 = states[0]
                for field_name in (
                    "main_k_cache", "main_v_cache", "isoindex_msb", "isoindex_lsb", "isoindex_scale",
                    "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
                ):
                    getattr(st0, field_name).copy_(getattr(state_ref, field_name))
                _populate_metadata(metas[0])
                gathered_holder["buf"] = torch.cat(sends, dim=1)
                with monkeypatch.context() as mp:
                    mp.setattr(b12x_isoindex, "run_sharded_attention", _spy_sharded)
                    out0 = attns[0](source, metas[0]).clone()
                    torch.cuda.synchronize(device)
                assert len(captured_sel) == 1
                return out0, captured_sel[0], st0
            finally:
                gathered_holder["buf"] = None
                for sess in sessions:
                    sess.close()

        out_ref, sel_ref, st_ref = _run_unsharded_ref()
        # Non-vacuous check: live row 0 must hold a full 2048+ token selection, inactive rows all -1.
        assert int((sel_ref[0] >= 0).sum().item()) >= 2048
        assert (sel_ref[live_count:] == -1).all()

        out_primary, sel_primary, st_primary = _run_multirank_sharded(
            fused=(position_axes == 1), overlap=False
        )
        assert int((sel_primary[0] >= 0).sum().item()) >= 2048
        assert (sel_primary[live_count:] == -1).all()

        if check_unfused_and_overlap:
            out_unfused, sel_unfused, st_unfused = _run_multirank_sharded(fused=False, overlap=False)
            out_overlap, sel_overlap, st_overlap = _run_multirank_sharded(fused=True, overlap=True)
            for label, o_alt, s_alt, st_alt in (
                ("unfused", out_unfused, sel_unfused, st_unfused),
                ("overlap", out_overlap, sel_overlap, st_overlap),
            ):
                assert torch.equal(sel_primary, s_alt), f"fused vs {label} selected_positions mismatch"
                assert torch.equal(out_primary[:live_count], o_alt[:live_count]), f"fused vs {label} output mismatch"
                _assert_state_equal(st_primary, st_alt)

        _assert_state_equal(st_primary, st_ref)
        if z_param >= 50.0:
            # Exact 6-bit scoring (no Pass-1 Certain shortcut) produces identical selected sets.
            for row in range(tokens):
                ref_set = set(sel_ref[row][sel_ref[row] >= 0].tolist())
                shd_set = set(sel_primary[row][sel_primary[row] >= 0].tolist())
                assert shd_set == ref_set, f"TP{world_size} axes={position_axes} row {row} selection set mismatch"
        torch.testing.assert_close(out_primary[:live_count], out_ref[:live_count], atol=2e-2, rtol=2e-2)

    # 1. Standard z=1.0: exact bitwise parity across fused, unfused, and stream-overlapped sharded paths.
    _run_suite(position_axes=1, z_param=1.0, check_unfused_and_overlap=True)
    # 2. Exact 6-bit scoring (z=100.0): exact multi-rank selection-set parity for both 1-axis and 3-axis MRoPE.
    _run_suite(position_axes=1, z_param=100.0, check_unfused_and_overlap=False)
    _run_suite(position_axes=3, z_param=100.0, check_unfused_and_overlap=False)


@CUDA
@pytest.mark.parametrize("weight_mix", ["mxfp8+bf16", "mxfp8+mxfp8"])
@pytest.mark.parametrize("single_token", [True, False])
@pytest.mark.parametrize("position_axes", [1, 3])
@torch.no_grad()
def test_isoindex_async_overlap_parity_and_compile_cuda(
    tmp_path, weight_mix, single_token, position_axes
):
    """AsyncIsoIndexAttention matches serial PreparedAttention eagerly and under torch.compile."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from b12x.gemm.blockscaled import pack_weight
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention, QSAMetadata, QSAScratch
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexQSAState, IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    torch.manual_seed(9500 + int(single_token) * 10 + position_axes)
    gauges_path = tmp_path / f"iso_async_{weight_mix}_{int(single_token)}_{position_axes}.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device=device, qsa_layers=(3,), gauges_path=gauges_path
    )

    tokens, batch, context = (2, 2, 4096) if single_token else (6, 2, 4096)
    draft_tokens = 0 if single_token else 2
    pages = context // 128
    q_heads, kv_heads, hidden = 8, 2, 256

    module, bf16_weights, source, _, base_state, _, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=batch + 2,
        lsb_bits=4,
        position_axes=position_axes,
        q_heads=q_heads,
        kv_heads=kv_heads,
        hidden_size=hidden,
    )
    if draft_tokens:
        base_state = IsoIndexQSAState.allocate(
            pages=pages,
            slots=batch + 2,
            device=device,
            lsb_bits=4,
            page_size=128,
            position_axes=position_axes,
            draft_tokens=draft_tokens,
            kv_heads=kv_heads,
        )
    base_state.main_k_cache.copy_(
        (torch.randn(base_state.main_k_cache.shape, device=device) * 0.15).to(torch.float8_e4m3fn)
    )
    base_state.main_v_cache.copy_(
        (torch.randn(base_state.main_v_cache.shape, device=device) * 0.15).to(torch.float8_e4m3fn)
    )
    base_state.isoindex_msb.random_(0, 256)
    base_state.isoindex_lsb.random_(0, 256)
    base_state.isoindex_scale.uniform_(0.5, 1.5)
    base_state.raw_k_ring.normal_(0.0, 0.1)
    base_state.raw_logical_positions[1, :3].copy_(torch.tensor([1500, 1501, 1502], device=device))
    base_state.raw_rope_positions[1, :3].fill_(1500)
    base_state.raw_interval_start_positions[1] = 1500
    base_state.raw_interval_start_positions[2] = 1596

    def _pack_mxfp8(tensor: torch.Tensor):
        m, k = tensor.shape
        vals = tensor.float().clamp(-2.0, 2.0).to(torch.float8_e4m3fn).contiguous()
        scales = torch.full((m, k // 32), 127, dtype=torch.uint8, device=device)
        return pack_weight(vals, scales, recipe="mxfp8")

    weights = {
        "qkv_proj": _pack_mxfp8(bf16_weights["qkv_proj"]),
        "indexer.index_qk_proj": (
            _pack_mxfp8(bf16_weights["indexer.index_qk_proj"])
            if weight_mix == "mxfp8+mxfp8"
            else bf16_weights["indexer.index_qk_proj"]
        ),
        "o_proj": bf16_weights["o_proj"],
    }

    def _clone_state(src):
        return IsoIndexQSAState(
            main_k_cache=src.main_k_cache.clone(),
            main_v_cache=src.main_v_cache.clone(),
            isoindex_msb=src.isoindex_msb.clone(),
            isoindex_lsb=src.isoindex_lsb.clone(),
            isoindex_scale=src.isoindex_scale.clone(),
            raw_k_ring=src.raw_k_ring.clone(),
            raw_logical_positions=src.raw_logical_positions.clone(),
            raw_rope_positions=src.raw_rope_positions.clone(),
            raw_interval_start_positions=src.raw_interval_start_positions.clone(),
            lsb_bits=src.lsb_bits,
        )

    def _fill_meta(md):
        md.main_block_table[0, : pages // 2].copy_(torch.arange(0, pages // 2, dtype=torch.int32, device=device))
        md.compressed_block_table[0, : pages // 2].copy_(torch.arange(0, pages // 2, dtype=torch.int32, device=device))
        md.main_block_table[1, : pages // 2].copy_(torch.arange(pages // 2, pages, dtype=torch.int32, device=device))
        md.compressed_block_table[1, : pages // 2].copy_(torch.arange(pages // 2, pages, dtype=torch.int32, device=device))
        md.raw_state_slot_ids.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        md.iso_raw_state_slot_ids.copy_(torch.tensor([1, 2, -1], dtype=torch.int64, device=device))
        if single_token:
            md.request_ids.copy_(torch.tensor([0, 1], dtype=torch.int64, device=device))
            md.query_positions.copy_(torch.tensor([1503, 1601], dtype=torch.int64, device=device))
            md.rope_positions[0].copy_(torch.tensor([1503, 10, 20], device=device))
            md.rope_positions[1].copy_(torch.tensor([1601, 30, 40], device=device))
            md.sequence_lengths.copy_(torch.tensor([1504, 1602], dtype=torch.int32, device=device))
            md.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device=device))
            md.slot_mapping.copy_(torch.tensor([1503, (pages // 2) * 128 + 1601 - 1536], dtype=torch.int64, device=device))
            md.iso_request_ids.copy_(torch.tensor([0, 1], dtype=torch.int64, device=device))
            md.iso_query_positions.copy_(torch.tensor([1503, 1601], dtype=torch.int64, device=device))
            md.iso_sequence_lengths.copy_(torch.tensor([1504, 1602, 0], dtype=torch.int32, device=device))
        else:
            md.request_ids.copy_(torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int64, device=device))
            md.query_positions.copy_(torch.tensor([1501, 1502, 1503, 1599, 1600, -1], dtype=torch.int64, device=device))
            for i, p in enumerate([1501, 1502, 1503, 1599, 1600, -1]):
                if p >= 0:
                    md.rope_positions[i].copy_(torch.tensor([p, i + 1, i + 5], device=device))
                else:
                    md.rope_positions[i].fill_(-1)
            md.sequence_lengths.copy_(torch.tensor([1504, 1601], dtype=torch.int32, device=device))
            md.query_start_loc.copy_(torch.tensor([0, 3, 5], dtype=torch.int32, device=device))
            md.slot_mapping.copy_(
                torch.tensor([1501, 1502, 1503, (pages // 2) * 128 + 63, (pages // 2) * 128 + 64, -1], dtype=torch.int64, device=device)
            )
            md.iso_request_ids.copy_(torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.int64, device=device))
            md.iso_query_positions.copy_(torch.tensor([1501, 1502, 1503, 1599, 1600, 0], dtype=torch.int64, device=device))
            md.iso_sequence_lengths.copy_(torch.tensor([1504, 1601, 0], dtype=torch.int32, device=device))
        md.is_prefilling.zero_()

    outs = {}
    states = {}
    for overlap in (False, True):
        st = _clone_state(base_state)
        md = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True)
        sc = QSAScratch.allocate(tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden)
        arena = ScratchArena(device, overlap=overlap)
        session = preparation_session(
            device=device,
            checkpoint=f"iso_async_{weight_mix}_{int(single_token)}_{position_axes}_{int(overlap)}",
            compile_workers=1,
            autotune_effort="off",
        )
        session.__enter__()
        try:
            attn = PreparedAttention(
                module, weights, source, sc, st, md, rotary,
                workspace=arena, projection_workspace=arena,
                session=session, name=f"async_ov{int(overlap)}",
                draft_tokens=draft_tokens,
                isoindex_gauge=sidecar.layers[3], isoindex_tables=sidecar.tables, isoindex_z=1.0,
                single_token_per_request=single_token,
            ).functional(session=session)
            session.register_scratch(arena)
            session.tune(show_progress=False)
            if overlap:
                assert attn.async_isoindex is not None
                assert (attn.parallel_projections is not None) == (weight_mix == "mxfp8+mxfp8")
            else:
                assert attn.async_isoindex is None
            _fill_meta(md)
            out = attn(source, md).clone()
            torch.cuda.synchronize(device)
            outs[overlap] = out
            states[overlap] = _clone_state(st)
            if overlap:
                for field_name in (
                    "main_k_cache", "main_v_cache", "isoindex_msb", "isoindex_lsb", "isoindex_scale",
                    "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
                ):
                    getattr(st, field_name).copy_(getattr(base_state, field_name))
                compiled = torch.compile(lambda x: attn(x, md), fullgraph=True)
                out_compiled = compiled(source).clone()
                torch.cuda.synchronize(device)
                assert torch.equal(out_compiled, outs[False])
                assert torch.equal(st.isoindex_msb, states[False].isoindex_msb)
                assert torch.equal(st.raw_k_ring, states[False].raw_k_ring)
        finally:
            session.close()

    assert torch.equal(outs[True], outs[False])
    for field_name in (
        "main_k_cache", "main_v_cache", "isoindex_msb", "isoindex_lsb", "isoindex_scale",
        "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
    ):
        assert torch.equal(getattr(states[True], field_name), getattr(states[False], field_name))


@CUDA
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("position_axes", [1, 3])
@torch.no_grad()
def test_isoindex_sharded_qsa_row_mode_multirank_parity_cuda(
    tmp_path, monkeypatch, world_size, position_axes
):
    """Row-split IsoIndex TP2/TP4 matches unsharded TP1 selection sets, state, and output."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    b12x_isoindex = pytest.importorskip("b12x.attention.isoindex")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if not b12x_isoindex.is_supported(device):
        pytest.skip("IsoIndex requires SM120/SM121")

    from types import SimpleNamespace
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention, QSAMetadata, QSAScratch
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexQSAState, IsoIndexSidecar
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    torch.manual_seed(9700 + world_size * 10 + position_axes)
    gathered_holder: dict[str, torch.Tensor | None] = {"buf": None}

    class _ReplayAllGather:
        def __init__(self, send_ex, gathered_ex, **_kw):
            self.last_send: torch.Tensor | None = None

        def functional(self, *, session):
            del session
            return self

        def __call__(self, send, *, dependencies=()):
            del dependencies
            self.last_send = send.clone()
            buf = gathered_holder["buf"]
            return torch.cat([send] * world_size, dim=1) if buf is None else buf

    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", _ReplayAllGather)

    gauges_path = tmp_path / f"iso_row_parity_w{world_size}_ax{position_axes}.safetensors"
    b12x_isoindex.save_gauges({3: b12x_isoindex.build_identity_gauge("cpu")}, gauges_path)
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device=device, qsa_layers=(3,), gauges_path=gauges_path
    )

    tokens, batch, context = 512, 1, 4096
    pages = context // 128
    live, start_pos = 380, 2400
    module, weights, source, _, state_ref, _, rotary = _make_synthetic_qsa_attention_inputs(
        device,
        tokens=tokens,
        batch=batch,
        context=context,
        pages=pages,
        slots=batch + 2,
        lsb_bits=4,
        position_axes=position_axes,
        q_heads=8,
        kv_heads=1,
        hidden_size=256,
    )
    state_ref.main_k_cache.copy_(
        (torch.randn(state_ref.main_k_cache.shape, device=device) * 0.2).to(torch.float8_e4m3fn)
    )
    state_ref.main_v_cache.copy_(
        (torch.randn(state_ref.main_v_cache.shape, device=device) * 0.2).to(torch.float8_e4m3fn)
    )
    state_ref.isoindex_msb.random_(0, 256)
    state_ref.isoindex_lsb.random_(0, 256)
    state_ref.isoindex_scale.uniform_(0.5, 2.0)
    source.normal_(0.0, 0.3)

    def _clone_state(src):
        return IsoIndexQSAState(
            main_k_cache=src.main_k_cache.clone(),
            main_v_cache=src.main_v_cache.clone(),
            isoindex_msb=src.isoindex_msb.clone(),
            isoindex_lsb=src.isoindex_lsb.clone(),
            isoindex_scale=src.isoindex_scale.clone(),
            raw_k_ring=src.raw_k_ring.clone(),
            raw_logical_positions=src.raw_logical_positions.clone(),
            raw_rope_positions=src.raw_rope_positions.clone(),
            raw_interval_start_positions=src.raw_interval_start_positions.clone(),
            lsb_bits=src.lsb_bits,
        )

    def _fill_meta(md):
        md.main_block_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
        md.compressed_block_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
        md.raw_state_slot_ids.fill_(1)
        md.iso_raw_state_slot_ids.copy_(torch.tensor([1, -1], dtype=torch.int64, device=device))
        pos = torch.arange(start_pos, start_pos + live, dtype=torch.int64, device=device)
        md.request_ids[:live].fill_(0)
        md.request_ids[live:].fill_(-1)
        md.query_positions[:live].copy_(pos)
        md.query_positions[live:].fill_(-1)
        md.rope_positions[:live, 0].copy_(pos)
        md.rope_positions[:live, 1].copy_(pos // 2)
        md.rope_positions[:live, 2].copy_(pos // 3)
        md.rope_positions[live:].fill_(-1)
        md.sequence_lengths.fill_(start_pos + live)
        md.query_start_loc.copy_(torch.tensor([0, live], dtype=torch.int32, device=device))
        md.is_prefilling.fill_(True)
        md.slot_mapping[:live].copy_(pos)
        md.slot_mapping[live:].fill_(-1)
        md.iso_request_ids[:live].fill_(0)
        md.iso_request_ids[live:].fill_(1)
        md.iso_query_positions[:live].copy_(pos)
        md.iso_query_positions[live:].fill_(0)
        md.iso_sequence_lengths.copy_(torch.tensor([start_pos + live, 0], dtype=torch.int32, device=device))

    orig_iso_run = b12x_isoindex.run
    orig_sharded_attn = b12x_isoindex.run_sharded_attention
    ref_sel_box: list[torch.Tensor] = []

    def _spy_run(binding, **kw):
        res = orig_iso_run(binding, **kw)
        if not kw.get("cache_only", False):
            ref_sel_box.append(binding.selected_positions.clone())
        return res

    ref_state = _clone_state(state_ref)
    ref_md = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True)
    ref_sc = QSAScratch.allocate(tokens, device, q_heads=8, kv_heads=1, hidden_size=256)
    ref_arena = ScratchArena(device, overlap=False)
    ref_sess = preparation_session(
        device=device, checkpoint=f"iso_row_ref_w{world_size}_ax{position_axes}", compile_workers=1, autotune_effort="off"
    )
    ref_sess.__enter__()
    try:
        ref_attn = PreparedAttention(
            module, weights, source, ref_sc, ref_state, ref_md, rotary,
            workspace=ref_arena, projection_workspace=ref_arena,
            session=ref_sess, name="ref_row",
            isoindex_gauge=sidecar.layers[3], isoindex_tables=sidecar.tables, isoindex_z=1.0,
        ).functional(session=ref_sess)
        ref_sess.register_scratch(ref_arena)
        ref_sess.tune(show_progress=False)
        _fill_meta(ref_md)
        with monkeypatch.context() as mp:
            mp.setattr(b12x_isoindex, "run", _spy_run)
            ref_out = ref_attn(source, ref_md).clone()
            torch.cuda.synchronize(device)
    finally:
        ref_sess.close()

    ref_sel = ref_sel_box[0]
    assert int((ref_sel[0] >= 0).sum().item()) >= 2048
    assert (ref_sel[live:] == -1).all()

    shd_sel_box: list[torch.Tensor] = []

    def _spy_sharded(binding, **kw):
        shd_sel_box.append(binding.selected_positions.clone())
        return orig_sharded_attn(binding, **kw)

    sessions, attns, states, metas, sends = [], [], [], [], []
    try:
        for rank in range(world_size):
            st_r = _clone_state(state_ref)
            md_r = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device, page_size=128, isoindex=True)
            sc_r = QSAScratch.allocate(tokens, device, q_heads=8, kv_heads=1, hidden_size=256)
            arena = ScratchArena(device, overlap=False)
            sess = preparation_session(
                device=device,
                checkpoint=f"iso_row_shd_w{world_size}_ax{position_axes}_r{rank}",
                compile_workers=1,
                autotune_effort="off",
            )
            sess.__enter__()
            sessions.append(sess)
            attn = PreparedAttention(
                module, weights, source, sc_r, st_r, md_r, rotary,
                workspace=arena, projection_workspace=arena,
                session=sess, name=f"shd_row_r{rank}",
                shard=SimpleNamespace(rank=rank, world_size=world_size),
                qsa_gather_runtime=SimpleNamespace(),
                qsa_shard_mode="row",
                isoindex_gauge=sidecar.layers[3], isoindex_tables=sidecar.tables, isoindex_z=1.0,
            ).functional(session=sess)
            sess.register_scratch(arena)
            sess.tune(show_progress=False)
            _fill_meta(md_r)
            attns.append(attn)
            states.append(st_r)
            metas.append(md_r)

        gathered_holder["buf"] = None
        for rank in range(world_size):
            attns[rank](source, metas[rank])
            torch.cuda.synchronize(device)
            sends.append(attns[rank].sharded.gather.last_send.clone())

        for field_name in (
            "main_k_cache", "main_v_cache", "isoindex_msb", "isoindex_lsb", "isoindex_scale",
            "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
        ):
            getattr(states[0], field_name).copy_(getattr(state_ref, field_name))
        _fill_meta(metas[0])
        gathered_holder["buf"] = torch.cat(sends, dim=1)
        with monkeypatch.context() as mp:
            mp.setattr(b12x_isoindex, "run_sharded_attention", _spy_sharded)
            shd_out = attns[0](source, metas[0]).clone()
            torch.cuda.synchronize(device)

        shd_sel = shd_sel_box[0]
        for row in range(tokens):
            assert set(shd_sel[row][shd_sel[row] >= 0].tolist()) == set(
                ref_sel[row][ref_sel[row] >= 0].tolist()
            ), f"row {row} selection set mismatch"
        assert (shd_sel[live:] == -1).all()
        torch.testing.assert_close(shd_out[:live], ref_out[:live], atol=2e-3, rtol=2e-3)
        assert (shd_out[live:] == 0).all()
        for field_name in (
            "isoindex_msb", "isoindex_lsb", "isoindex_scale",
            "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
        ):
            assert torch.equal(getattr(states[0], field_name), getattr(ref_state, field_name))
    finally:
        gathered_holder["buf"] = None
        for sess in sessions:
            sess.close()


@CUDA
@torch.no_grad()
def test_isoindex_sharded_expand_kernels_bounds_and_sentinels_cuda():
    """Sharded IsoIndex expand kernels emit -1 for OOB requests, negative positions, and -1 group IDs."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    import triton
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded

    batch = 2
    rows = 4
    topk = qsa_sharded.GROUP_BUDGET
    width = qsa_sharded.SELECTION_WIDTH
    # Row 0: OOB req >= BATCH with positive pos=10 (must be all -1, zero tail leakage).
    # Row 1: valid req=0 with negative pos=-2 (must be all -1, zero negative tail leakage).
    # Row 2: inactive req=-1 with positive pos=15 (must be all -1).
    # Row 3: active req=0 with pos=14 (3 full groups + tail [12, 13, 14]), with one missing group_id=-1.
    req_ids = torch.tensor([batch, 0, -1, 0], dtype=torch.int64, device=device)
    query_pos = torch.tensor([10, -2, 15, 14], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([20, 20], dtype=torch.int32, device=device)

    expected_row3 = torch.full((width,), -1, dtype=torch.int32, device=device)
    # Two valid groups (0, 2) + one missing group (-1) + tail [12, 13, 14] at slots 12..14.
    expected_row3[0:4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    expected_row3[4:8] = torch.tensor([8, 9, 10, 11], dtype=torch.int32, device=device)
    expected_row3[8:12] = -1
    expected_row3[12:15] = torch.tensor([12, 13, 14], dtype=torch.int32, device=device)

    # 1. _merge_and_expand_isoindex_2_kernel (TP2 fused merge+expand)
    gathered2 = torch.full((rows, 4 * topk), -1, dtype=torch.int32, device=device)
    # Place valid groups 0 and 2 on rank 0 for row 3; remaining entries stay -1.
    gathered2[3, 0] = 0x40000000  # positive orderable score
    gathered2[3, 1] = 0x3F800000
    gathered2[3, topk + 0] = 0
    gathered2[3, topk + 1] = 2
    sel2 = torch.full((rows, width), 77, dtype=torch.int32, device=device)
    qsa_sharded._merge_and_expand_isoindex_2_kernel[(rows,)](
        gathered2, req_ids, query_pos, seq_lens, sel2, sel2.stride(0),
        BATCH=batch, TOPK=topk, COMPRESS_RATIO=4, SELECTION_WIDTH=width, num_warps=8,
    )
    torch.cuda.synchronize(device)
    assert (sel2[:3] == -1).all()
    assert torch.equal(sel2[3], expected_row3)

    # 2. _expand_isoindex_groups_kernel (TP4 expand)
    merged = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    merged[3, 0] = 0
    merged[3, 1] = 2
    sel4 = torch.full((rows, width), 77, dtype=torch.int32, device=device)
    qsa_sharded._expand_isoindex_groups_kernel[(rows,)](
        merged, req_ids, query_pos, seq_lens, sel4, merged.stride(0), sel4.stride(0),
        BATCH=batch, GROUP_BUDGET=topk, COMPRESS_RATIO=4, SELECTION_WIDTH=width,
        BLOCK_W=triton.next_power_of_2(width), num_warps=8,
    )
    torch.cuda.synchronize(device)
    assert (sel4[:3] == -1).all()
    assert torch.equal(sel4[3], expected_row3)

    # 3. _expand_row_split_groups_kernel (row-split expand)
    row_tokens = 64
    r_req = torch.full((row_tokens,), -1, dtype=torch.int64, device=device)
    r_pos = torch.full((row_tokens,), -1, dtype=torch.int64, device=device)
    r_req[:4].copy_(req_ids)
    r_pos[:4].copy_(query_pos)
    gathered_row = torch.full((32, 2 * topk), -1, dtype=torch.int32, device=device)
    gathered_row[3, 0] = 0
    gathered_row[3, 1] = 2
    sel_row = torch.full((row_tokens, width), 77, dtype=torch.int32, device=device)
    qsa_sharded._expand_row_split_groups_kernel[(row_tokens,)](
        gathered_row, r_req, r_pos, seq_lens, sel_row,
        gathered_row.stride(0), sel_row.stride(0),
        BATCH=batch, WORLD=2, ROW_BLOCK=32, GROUP_BUDGET=topk,
        COMPRESS_RATIO=4, SELECTION_WIDTH=width, num_warps=8,
    )
    torch.cuda.synchronize(device)
    assert (sel_row[:3] == -1).all()
    assert torch.equal(sel_row[3], expected_row3)
    assert (sel_row[4:] == -1).all()
