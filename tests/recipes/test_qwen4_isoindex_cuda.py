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
