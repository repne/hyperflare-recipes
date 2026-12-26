# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP-sharded QSA representative scoring and top-k selection over replicated compressed caches.

Both modes keep ``compressed_k_cache`` and ``raw_k_ring`` identically replicated
across ranks (via ``cache_only=True``), so Helios KV cache allocation,
checkpointing, and offload contracts remain unchanged:

- **row** (prefill chunks, ``tokens >= 512``): each rank scores and selects
  interleaved 32-row blocks (``block % world_size == rank`` for causal load
  balance), all-gathers only the ``512`` int32 group IDs per row, and expands
  them directly into ``selected_positions`` with bitwise-identical output.
- **group** (decode / speculative verification, ``tokens <= 128``): each rank
  scores and selects its striped compressed pages (``page % world_size == rank``),
  packs sorted ``(score, global_group_id)`` candidates, all-gathers across ranks,
  and merges to the exact global top-512 groups (higher FP32 score first, then
  lower global group ID).

Every rank constructs an identical ``QsaQuery`` (``dcp_size=1, dcp_rank=0``) and
reads its rank identity from a one-element int64 device tensor so AOT compiled
forwards share one binary across all TP ranks without rank guards.
"""

from __future__ import annotations

import itertools
import weakref

import torch
import triton
import triton.language as tl
from b12x.attention import qsa
from b12x.attention.qsa import run_sharded_attention as _run_attention
from b12x.preparation import PreparedCall

from hyperflare_recipes.components.collectives import PreparedAllGather, _roce
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

from .isoindex import (
    ISOINDEX_SIDECAR_KEYS,
    b12x_isoindex_module,
    bind_qsa_plan,
    qsa_state_tensors,
    resolve_qsa_binding_kwargs,
)

ROW_BLOCK = 32
GROUP_BUDGET = 512
COMPRESS_RATIO = 4
COMPRESSED_PAGE_SIZE = 16
SELECTION_WIDTH = 2051
DECODE_MAX_ROWS = 128
PREFILL_MIN_ROWS = 512
DECODE_GATHER_COLUMNS = GROUP_BUDGET * 4  # 512 fp32 + 512 int32 viewed as 2048 bf16
PREFILL_GATHER_COLUMNS = GROUP_BUDGET * 2  # 512 int32 viewed as 1024 bf16
DEFAULT_SCORE_WORKSPACE_BYTES = 128 << 20
# Covers 32,768 groups (128k context) + 512 carry slots in a single pass for 4096 rows.
SM120_PREFILL_SCORE_WORKSPACE_BYTES = (32768 + GROUP_BUDGET) * 4096 * 4

_SHARDED_CONTEXTS = weakref.WeakValueDictionary()
_SHARDED_HANDLES = itertools.count()

_RAW_MUTABLE_FIELDS = (
    "raw_k_ring",
    "raw_logical_positions",
    "raw_rope_positions",
    "raw_interval_start_positions",
)
_CACHE_MUTABLE_FIELDS = ("compressed_k_cache", *_RAW_MUTABLE_FIELDS)
_ISOINDEX_CACHE_MUTABLE_FIELDS = (
    "isoindex_msb",
    "isoindex_lsb",
    "isoindex_scale",
    *_RAW_MUTABLE_FIELDS,
)
_SHARED_CONSTANT_NAMES = (
    "index_q_norm_weight",
    "index_k_norm_weight",
    "rope_cos",
    "rope_sin",
    "k_descale",
    "v_descale",
)
_QSA_COMMON_CONSTANT_NAMES = (
    "main_k_cache",
    "main_v_cache",
    *_CACHE_MUTABLE_FIELDS,
    *_SHARED_CONSTANT_NAMES,
)
_ISOINDEX_COMMON_CONSTANT_NAMES = (
    "main_k_cache",
    "main_v_cache",
    *_ISOINDEX_CACHE_MUTABLE_FIELDS,
    *_SHARED_CONSTANT_NAMES,
    *ISOINDEX_SIDECAR_KEYS,
)
_FULL_DYNAMIC_FIELDS = (
    "query",
    "index_query",
    "raw_index_key",
    "request_ids",
    "query_positions",
    "rope_positions",
    "sequence_lengths",
    "query_start_loc",
    "num_accepted_tokens",
    "is_prefilling",
)


def sharded_decode_max_rows(
    *,
    context: int,
    max_rows: int,
    world_size: int,
    page_size: int = COMPRESSED_PAGE_SIZE * COMPRESS_RATIO,
) -> int:
    """Return the per-rank row cap for group-split QSA decode gathers, or 0 when ineligible."""
    if world_size in (2, 4) and context % (page_size * world_size) == 0:
        return min(DECODE_MAX_ROWS, max_rows)
    return 0


def sharded_prefill_max_rows(*, prefill_chunk_size: int, world_size: int) -> int:
    """Return the per-rank row cap for row-split QSA prefill gathers, or 0 when ineligible."""
    if (
        world_size in (2, 4)
        and prefill_chunk_size >= PREFILL_MIN_ROWS
        and prefill_chunk_size % (ROW_BLOCK * world_size) == 0
    ):
        return prefill_chunk_size // world_size
    return 0


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


@triton.jit
def _orderable(scores):
    bits = (scores + 0.0).to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 2147483647, bits)


@triton.jit
def _candidate_keys_from_ordered(ord_score, group):
    # Higher score first, then lower global group ID; missing (-1) sorts below every present entry.
    keys = (ord_score.to(tl.int64) << 32) | (2147483647 - group)
    return tl.where(group >= 0, keys, -9223372036854775808)


@triton.jit
def _candidate_keys(score, group):
    return _candidate_keys_from_ordered(_orderable(score), group)


@triton.jit
def _prepare_group_inputs_kernel(
    FullTable, HalfTable, RequestIds, QueryPositions, SeqLengths, Rank,
    LocalPositions, LocalSeqLengths, GlobalEligible,
    IsoReq, IsoPos, IsoSeqLengths,
    full_stride, half_stride,
    HALF_WIDTH: tl.constexpr, TILES: tl.constexpr, BATCH: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr,
    PAGE_GROUPS: tl.constexpr, WORLD: tl.constexpr,
    EMIT_ISO_SENTINELS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    rank = tl.load(Rank).to(tl.int64)
    table_programs = BATCH * TILES
    if pid < table_programs:
        batch = pid // TILES
        tile = pid % TILES
        cols = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = cols < HALF_WIDTH
        src_cols = cols.to(tl.int64) * WORLD + rank
        vals = tl.load(FullTable + batch.to(tl.int64) * full_stride + src_cols, mask=mask, other=-1)
        tl.store(HalfTable + batch.to(tl.int64) * half_stride + cols, vals, mask=mask)
    else:
        round_g = PAGE_GROUPS * WORLD
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < ROWS
        req = tl.load(RequestIds + r_offs, mask=r_mask, other=-1).to(tl.int64)
        in_batch = r_mask & (req >= 0) & (req < BATCH)
        pos = tl.load(QueryPositions + r_offs, mask=in_batch, other=-1).to(tl.int64)
        active = in_batch & (pos >= 0)
        seq_len = tl.load(SeqLengths + tl.where(active, req, 0), mask=active, other=0).to(tl.int64)
        g_elig = tl.where(active, tl.minimum(tl.maximum(pos + 1, 0) // 4, tl.maximum(seq_len, 0) // 4), 0)
        rem = g_elig % round_g
        l_elig = (g_elig // round_g) * PAGE_GROUPS + tl.minimum(tl.maximum(rem - rank * PAGE_GROUPS, 0), PAGE_GROUPS)
        local_pos = tl.where(active, tl.where(l_elig > 0, l_elig * 4 - 1, 0), -1)
        tl.store(LocalPositions + r_offs, local_pos, mask=r_mask)
        tl.store(GlobalEligible + r_offs, g_elig.to(tl.int32), mask=r_mask)
        if EMIT_ISO_SENTINELS:
            tl.store(IsoReq + r_offs, tl.where(active, req, BATCH), mask=r_mask)
            tl.store(IsoPos + r_offs, tl.where(active, local_pos, 0), mask=r_mask)

        b_offs = tl.arange(0, BLOCK_B)
        b_mask = b_offs < BATCH
        seq_g = tl.maximum(tl.load(SeqLengths + b_offs, mask=b_mask, other=0).to(tl.int64), 0) // 4
        b_rem = seq_g % round_g
        l_seq_g = (seq_g // round_g) * PAGE_GROUPS + tl.minimum(tl.maximum(b_rem - rank * PAGE_GROUPS, 0), PAGE_GROUPS)
        local_seq_tokens = (l_seq_g * 4).to(tl.int32)
        tl.store(LocalSeqLengths + b_offs, local_seq_tokens, mask=b_mask)
        if EMIT_ISO_SENTINELS:
            tl.store(IsoSeqLengths + b_offs, local_seq_tokens, mask=b_mask)
            tl.store(
                IsoSeqLengths + b_offs + BATCH,
                tl.zeros_like(local_seq_tokens),
                mask=(b_offs == 0),
            )


@triton.jit
def _pack_group_candidates_kernel(
    LocalIds, LocalScores, Packed, Rank,
    PAGE_GROUPS: tl.constexpr, WORLD: tl.constexpr, TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    rank = tl.load(Rank).to(tl.int64)
    idx = tl.arange(0, TOPK)
    lg = tl.load(LocalIds + row * TOPK + idx).to(tl.int64)
    sc = tl.load(LocalScores + row * TOPK + idx)
    global_id = tl.where(
        lg >= 0,
        (lg // PAGE_GROUPS) * (PAGE_GROUPS * WORLD) + rank * PAGE_GROUPS + (lg % PAGE_GROUPS),
        -1,
    )
    keys = tl.sort(_candidate_keys(sc, global_id), descending=True)
    present = keys != -9223372036854775808
    # Store the lossless 32-bit orderable score directly so cross-rank merge preserves all FP32 bits.
    out_ord = (keys >> 32).to(tl.int32)
    out_id = (2147483647 - (keys & 4294967295)).to(tl.int32)
    out_base = Packed + row * (TOPK * 2)
    tl.store(out_base + idx, tl.where(present, out_ord, -2147483648))
    tl.store(out_base + TOPK + idx, tl.where(present, out_id, -1))


@triton.jit
def _merge_and_expand_group_candidates_2_kernel(
    Gathered, GlobalEligible, RequestIds, QueryPositions, SelectedPositions,
    selected_stride,
    TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr, SELECTION_WIDTH: tl.constexpr,
):
    # Fuses TP2 exact 1-step bitonic merge, ascending group-ID sort, and group-to-position expansion.
    row = tl.program_id(0)
    idx = tl.arange(0, TOPK)
    rev = TOPK - 1 - idx
    base0 = Gathered + row.to(tl.int64) * (4 * TOPK)
    base1 = base0 + 2 * TOPK
    o0 = tl.load(base0 + idx)
    i0 = tl.load(base0 + TOPK + idx).to(tl.int64)
    o1 = tl.load(base1 + rev)
    i1 = tl.load(base1 + TOPK + rev).to(tl.int64)
    keys = tl.maximum(_candidate_keys_from_ordered(o0, i0), _candidate_keys_from_ordered(o1, i1))
    present = keys != -9223372036854775808
    gid = tl.where(present, (2147483647 - (keys & 4294967295)).to(tl.int32), 2147483647)
    sorted_gid = tl.sort(gid, descending=False)
    final_gid = tl.where(sorted_gid < 2147483647, sorted_gid, -1)

    req = tl.load(RequestIds + row).to(tl.int64)
    real = req >= 0
    position = tl.load(QueryPositions + row).to(tl.int64)
    active = real & (position >= 0)
    eligible = tl.where(active, tl.load(GlobalEligible + row), 0)
    selected_groups = tl.minimum(eligible, TOPK)
    expanded_count = selected_groups * COMPRESS_RATIO
    tail_start = ((position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_length = tl.where(active, tl.maximum(position + 1 - tail_start, 0), 0)

    lanes = tl.arange(0, COMPRESS_RATIO)[None, :]
    cols = idx[:, None] * COMPRESS_RATIO + lanes
    expanded = tl.where(final_gid[:, None] >= 0, final_gid[:, None] * COMPRESS_RATIO + lanes, -1)
    tail_col = cols - expanded_count
    in_tail = (tail_col >= 0) & (tail_col < tail_length)
    vals = tl.where(
        cols < expanded_count,
        expanded,
        tl.where(in_tail, (tail_start + tail_col).to(tl.int32), -1),
    )
    out_row = SelectedPositions + row.to(tl.int64) * selected_stride
    tl.store(out_row + cols, vals.to(tl.int32))

    tail_cols = TOPK * COMPRESS_RATIO + tl.arange(0, COMPRESS_RATIO)
    t_col = tail_cols - expanded_count
    t_in = (t_col >= 0) & (t_col < tail_length)
    t_vals = tl.where(t_in, (tail_start + t_col).to(tl.int32), -1)
    tl.store(out_row + tail_cols, t_vals.to(tl.int32), mask=tail_cols < SELECTION_WIDTH)


@triton.jit
def _merge_and_expand_isoindex_2_kernel(
    Gathered, RequestIds, QueryPositions, SeqLengths, SelectedPositions,
    selected_stride,
    BATCH: tl.constexpr, TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
):
    # TP2 IsoIndex exact 1-step bitonic merge, ascending group-ID sort, and expansion with
    # inline global eligible count (no _prepare_group_inputs_kernel dependency).
    row = tl.program_id(0)
    idx = tl.arange(0, TOPK)
    rev = TOPK - 1 - idx
    base0 = Gathered + row.to(tl.int64) * (4 * TOPK)
    base1 = base0 + 2 * TOPK
    o0 = tl.load(base0 + idx)
    i0 = tl.load(base0 + TOPK + idx).to(tl.int64)
    o1 = tl.load(base1 + rev)
    i1 = tl.load(base1 + TOPK + rev).to(tl.int64)
    keys = tl.maximum(_candidate_keys_from_ordered(o0, i0), _candidate_keys_from_ordered(o1, i1))
    present = keys != -9223372036854775808
    gid = tl.where(present, (2147483647 - (keys & 4294967295)).to(tl.int32), 2147483647)
    sorted_gid = tl.sort(gid, descending=False)
    final_gid = tl.where(sorted_gid < 2147483647, sorted_gid, -1)

    req = tl.load(RequestIds + row).to(tl.int64)
    real = req >= 0
    position = tl.load(QueryPositions + row).to(tl.int64)
    active = real & (req < BATCH) & (position >= 0)
    seq_len = tl.load(SeqLengths + tl.where(active, req, 0), mask=active, other=0).to(tl.int64)
    eligible = tl.where(
        active,
        tl.minimum(tl.maximum(position + 1, 0) // COMPRESS_RATIO, tl.maximum(seq_len, 0) // COMPRESS_RATIO),
        0,
    ).to(tl.int32)
    selected_groups = tl.minimum(eligible, TOPK)
    expanded_count = selected_groups * COMPRESS_RATIO
    tail_start = ((position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_length = tl.where(active, tl.maximum(position + 1 - tail_start, 0), 0)

    lanes = tl.arange(0, COMPRESS_RATIO)[None, :]
    cols = idx[:, None] * COMPRESS_RATIO + lanes
    expanded = tl.where(final_gid[:, None] >= 0, final_gid[:, None] * COMPRESS_RATIO + lanes, -1)
    tail_col = cols - expanded_count
    in_tail = (tail_col >= 0) & (tail_col < tail_length)
    vals = tl.where(
        cols < expanded_count,
        expanded,
        tl.where(in_tail, (tail_start + tail_col).to(tl.int32), -1),
    )
    out_row = SelectedPositions + row.to(tl.int64) * selected_stride
    tl.store(out_row + cols, vals.to(tl.int32))

    tail_cols = TOPK * COMPRESS_RATIO + tl.arange(0, COMPRESS_RATIO)
    t_col = tail_cols - expanded_count
    t_in = (t_col >= 0) & (t_col < tail_length)
    t_vals = tl.where(t_in, (tail_start + t_col).to(tl.int32), -1)
    tl.store(out_row + tail_cols, t_vals.to(tl.int32), mask=tail_cols < SELECTION_WIDTH)


@triton.jit
def _merge_group_candidates_n_kernel(Gathered, OutIds, WORLD: tl.constexpr, TOPK: tl.constexpr):
    # General WORLD-way exact merge (WORLD=4 -> 2048 candidates), preserving score-descending,
    # group-ID-ascending order to match unsharded b12x stable selection.
    row = tl.program_id(0)
    total: tl.constexpr = WORLD * TOPK
    idx = tl.arange(0, total)
    rank_idx = idx // TOPK
    local_idx = idx % TOPK
    base = Gathered + row * (total * 2) + rank_idx * (2 * TOPK)
    o = tl.load(base + local_idx)
    i = tl.load(base + TOPK + local_idx).to(tl.int64)
    keys = tl.sort(_candidate_keys_from_ordered(o, i), descending=True)
    present = (idx < TOPK) & (keys != -9223372036854775808)
    gid = tl.where(present, (2147483647 - (keys & 4294967295)).to(tl.int32), -1)
    tl.store(OutIds + row * TOPK + idx, gid, mask=idx < TOPK)


@triton.jit
def _expand_groups_kernel(
    TopkIds, GlobalEligible, RequestIds, QueryPositions, SelectedPositions,
    topk_stride, selected_stride,
    GROUP_BUDGET: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr, BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_W)
    col_mask = columns < SELECTION_WIDTH
    req = tl.load(RequestIds + row).to(tl.int64)
    real = req >= 0
    position = tl.load(QueryPositions + row).to(tl.int64)
    active = real & (position >= 0)
    eligible = tl.where(active, tl.load(GlobalEligible + row), 0)
    selected_groups = tl.minimum(eligible, GROUP_BUDGET)
    expanded_count = selected_groups * COMPRESS_RATIO
    group_cols = columns // COMPRESS_RATIO
    group_ids = tl.load(
        TopkIds + row.to(tl.int64) * topk_stride + group_cols,
        mask=col_mask & (columns < expanded_count),
        other=-1,
    )
    expanded = tl.where(group_ids >= 0, group_ids * COMPRESS_RATIO + columns % COMPRESS_RATIO, -1)
    tail_start = ((position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_length = tl.where(active, tl.maximum(position + 1 - tail_start, 0), 0)
    tail_col = columns - expanded_count
    in_tail = (tail_col >= 0) & (tail_col < tail_length)
    result = tl.where(
        columns < expanded_count,
        expanded,
        tl.where(in_tail, (tail_start + tail_col).to(tl.int32), -1),
    )
    tl.store(SelectedPositions + row.to(tl.int64) * selected_stride + columns, result, mask=col_mask)


@triton.jit
def _expand_isoindex_groups_kernel(
    TopkIds, RequestIds, QueryPositions, SeqLengths, SelectedPositions,
    topk_stride, selected_stride,
    BATCH: tl.constexpr, GROUP_BUDGET: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr, BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_W)
    col_mask = columns < SELECTION_WIDTH
    req = tl.load(RequestIds + row).to(tl.int64)
    real = req >= 0
    position = tl.load(QueryPositions + row).to(tl.int64)
    active = real & (req < BATCH) & (position >= 0)
    seq_len = tl.load(SeqLengths + tl.where(active, req, 0), mask=active, other=0).to(tl.int64)
    eligible = tl.where(
        active,
        tl.minimum(tl.maximum(position + 1, 0) // COMPRESS_RATIO, tl.maximum(seq_len, 0) // COMPRESS_RATIO),
        0,
    ).to(tl.int32)
    selected_groups = tl.minimum(eligible, GROUP_BUDGET)
    expanded_count = selected_groups * COMPRESS_RATIO
    group_cols = columns // COMPRESS_RATIO
    group_ids = tl.load(
        TopkIds + row.to(tl.int64) * topk_stride + group_cols,
        mask=col_mask & (columns < expanded_count),
        other=-1,
    )
    expanded = tl.where(group_ids >= 0, group_ids * COMPRESS_RATIO + columns % COMPRESS_RATIO, -1)
    tail_start = ((position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_length = tl.where(active, tl.maximum(position + 1 - tail_start, 0), 0)
    tail_col = columns - expanded_count
    in_tail = (tail_col >= 0) & (tail_col < tail_length)
    result = tl.where(
        columns < expanded_count,
        expanded,
        tl.where(in_tail, (tail_start + tail_col).to(tl.int32), -1),
    )
    tl.store(SelectedPositions + row.to(tl.int64) * selected_stride + columns, result, mask=col_mask)


@triton.jit
def _gather_row_split_inputs_kernel(
    IndexQ, Req, Pos, Rope, IsoReq, IsoPos, Rank,
    OutIndexQ, OutReq, OutPos, OutRope, OutIsoReq, OutIsoPos,
    iq_stride0, rope_stride0, rope_stride1,
    ROW_BLOCK: tl.constexpr, WORLD: tl.constexpr,
    AXES: tl.constexpr, HAS_ISO_SENTINELS: tl.constexpr,
):
    # Fuses all per-row interleaved block gathers (index_query + metadata) into one launch
    # using device rank_tensor so AOT compiled forwards stay rank-invariant.
    pid = tl.program_id(0).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    block = pid // ROW_BLOCK
    in_block = pid % ROW_BLOCK
    src_row = (block * WORLD + rank) * ROW_BLOCK + in_block

    q_offs = tl.arange(0, 512)
    q_vals = tl.load(IndexQ + src_row * iq_stride0 + q_offs)
    tl.store(OutIndexQ + pid * 512 + q_offs, q_vals)

    tl.store(OutReq + pid, tl.load(Req + src_row))
    tl.store(OutPos + pid, tl.load(Pos + src_row))
    if AXES == 1:
        tl.store(OutRope + pid, tl.load(Rope + src_row * rope_stride0))
    else:
        for ax in tl.static_range(AXES):
            tl.store(
                OutRope + pid * AXES + ax,
                tl.load(Rope + src_row * rope_stride0 + ax * rope_stride1),
            )
    if HAS_ISO_SENTINELS:
        tl.store(OutIsoReq + pid, tl.load(IsoReq + src_row))
        tl.store(OutIsoPos + pid, tl.load(IsoPos + src_row))


@triton.jit
def _expand_row_split_groups_kernel(
    GatheredIds, RequestIds, QueryPositions, SeqLengths, SelectedPositions,
    gathered_stride, selected_stride,
    BATCH: tl.constexpr, WORLD: tl.constexpr, ROW_BLOCK: tl.constexpr,
    GROUP_BUDGET: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
):
    # Fuses 32-row interleaved block unshuffle with single-load [512, 4] group-to-position expansion.
    row = tl.program_id(0)
    idx = tl.arange(0, GROUP_BUDGET)
    req = tl.load(RequestIds + row).to(tl.int64)
    real = req >= 0
    position = tl.load(QueryPositions + row).to(tl.int64)
    active = real & (req < BATCH) & (position >= 0)
    seq_len = tl.load(SeqLengths + tl.where(active, req, 0), mask=active, other=0).to(tl.int64)
    eligible = tl.where(active, tl.minimum(tl.maximum(position + 1, 0) // COMPRESS_RATIO, tl.maximum(seq_len, 0) // COMPRESS_RATIO), 0)
    selected_groups = tl.minimum(eligible, GROUP_BUDGET)
    expanded_count = selected_groups * COMPRESS_RATIO
    block = row // ROW_BLOCK
    in_block = row % ROW_BLOCK
    owner = block % WORLD
    local_row = (block // WORLD) * ROW_BLOCK + in_block
    group_ids = tl.load(
        GatheredIds + local_row.to(tl.int64) * gathered_stride + owner.to(tl.int64) * GROUP_BUDGET + idx,
        mask=idx < selected_groups,
        other=-1,
    )
    lanes = tl.arange(0, COMPRESS_RATIO)[None, :]
    cols = idx[:, None] * COMPRESS_RATIO + lanes
    expanded = tl.where(group_ids[:, None] >= 0, group_ids[:, None] * COMPRESS_RATIO + lanes, -1)
    tail_start = ((position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_length = tl.where(active, tl.maximum(position + 1 - tail_start, 0), 0)
    tail_col = cols - expanded_count
    in_tail = (tail_col >= 0) & (tail_col < tail_length)
    result = tl.where(
        cols < expanded_count,
        expanded,
        tl.where(in_tail, (tail_start + tail_col).to(tl.int32), -1),
    )
    out_row = SelectedPositions + row.to(tl.int64) * selected_stride
    tl.store(out_row + cols, result.to(tl.int32))

    tail_cols = GROUP_BUDGET * COMPRESS_RATIO + tl.arange(0, COMPRESS_RATIO)
    t_col = tail_cols - expanded_count
    t_in = (t_col >= 0) & (t_col < tail_length)
    t_vals = tl.where(t_in, (tail_start + t_col).to(tl.int32), -1)
    tl.store(out_row + tail_cols, t_vals.to(tl.int32), mask=tail_cols < SELECTION_WIDTH)


@torch.library.custom_op("flare::qsa_cache_only", mutates_args=("writes", "workspace"))
def _qsa_cache_only_op(
    source: torch.Tensor, reads: list[torch.Tensor], writes: list[torch.Tensor],
    workspace: torch.Tensor, handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_cache_only(reads, writes, workspace)


@_qsa_cache_only_op.register_fake
def _fake_qsa_cache_only(source, reads, writes, workspace, handle):
    pass


@torch.library.custom_op("flare::qsa_select_sharded", mutates_args=("send", "workspace"))
def _qsa_select_sharded_op(
    reads: list[torch.Tensor], send: torch.Tensor, workspace: torch.Tensor, handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_select(reads, send, workspace)


@_qsa_select_sharded_op.register_fake
def _fake_qsa_select_sharded(reads, send, workspace, handle):
    pass


@torch.library.custom_op(
    "flare::qsa_commit_and_select_sharded",
    mutates_args=("writes", "send", "workspace"),
)
def _qsa_commit_and_select_sharded_op(
    source: torch.Tensor,
    reads: list[torch.Tensor],
    writes: list[torch.Tensor],
    send: torch.Tensor,
    workspace: torch.Tensor,
    handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_commit_and_select(reads, writes, send, workspace)


@_qsa_commit_and_select_sharded_op.register_fake
def _fake_qsa_commit_and_select_sharded(source, reads, writes, send, workspace, handle):
    pass


@torch.library.custom_op("flare::qsa_attend_selected", mutates_args=("output", "workspace"))
def _qsa_attend_selected_op(
    reads: list[torch.Tensor], output: torch.Tensor, workspace: torch.Tensor, handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_attend(reads, output, workspace)


@_qsa_attend_selected_op.register_fake
def _fake_qsa_attend_selected(reads, output, workspace, handle):
    pass


@torch.library.custom_op(
    "flare::qsa_group_select_async",
    mutates_args=(
        "cache_writes", "aux_workspace", "aux_buffers",
        "selected_positions", "proj_outputs", "proj_workspaces",
    ),
)
def _qsa_group_select_async_op(
    source: torch.Tensor,
    projected_index_read: torch.Tensor | None,
    cache_reads: list[torch.Tensor],
    cache_writes: list[torch.Tensor],
    select_reads: list[torch.Tensor],
    aux_workspace: torch.Tensor,
    aux_buffers: list[torch.Tensor],
    selected_positions: torch.Tensor,
    proj_values: list[torch.Tensor],
    proj_scales: list[torch.Tensor],
    proj_outputs: list[torch.Tensor],
    proj_workspaces: list[torch.Tensor],
    proj_plans: list[int],
    cache_ws_bytes: int,
    handle: int,
    stream_handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_group_select_async(
        source, projected_index_read, cache_reads, cache_writes, select_reads,
        aux_workspace, aux_buffers, selected_positions,
        proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
        cache_ws_bytes, stream_handle,
    )


@_qsa_group_select_async_op.register_fake
def _fake_qsa_group_select_async(
    source, projected_index_read, cache_reads, cache_writes, select_reads,
    aux_workspace, aux_buffers, selected_positions,
    proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
    cache_ws_bytes, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::qsa_group_select_async_flags",
    mutates_args=(
        "cache_writes", "aux_workspace", "aux_buffers",
        "selected_positions", "proj_outputs", "proj_workspaces", "proj_flags",
    ),
)
def _qsa_group_select_async_flags_op(
    source: torch.Tensor,
    projected_index_read: torch.Tensor | None,
    cache_reads: list[torch.Tensor],
    cache_writes: list[torch.Tensor],
    select_reads: list[torch.Tensor],
    aux_workspace: torch.Tensor,
    aux_buffers: list[torch.Tensor],
    selected_positions: torch.Tensor,
    proj_values: list[torch.Tensor],
    proj_scales: list[torch.Tensor],
    proj_outputs: list[torch.Tensor],
    proj_workspaces: list[torch.Tensor],
    proj_flags: list[torch.Tensor],
    proj_flag_indices: list[int],
    proj_plans: list[int],
    cache_ws_bytes: int,
    handle: int,
    stream_handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_group_select_async(
        source, projected_index_read, cache_reads, cache_writes, select_reads,
        aux_workspace, aux_buffers, selected_positions,
        proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
        cache_ws_bytes, stream_handle,
        proj_flags=proj_flags, proj_flag_indices=proj_flag_indices,
    )


@_qsa_group_select_async_flags_op.register_fake
def _fake_qsa_group_select_async_flags(
    source, projected_index_read, cache_reads, cache_writes, select_reads,
    aux_workspace, aux_buffers, selected_positions,
    proj_values, proj_scales, proj_outputs, proj_workspaces, proj_flags, proj_flag_indices, proj_plans,
    cache_ws_bytes, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::qsa_attend_joined",
    mutates_args=("output", "selected_positions", "workspace"),
)
def _qsa_attend_joined_op(
    reads: list[torch.Tensor],
    keepalive: list[torch.Tensor],
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    workspace: torch.Tensor,
    cache_ws_bytes: int,
    handle: int,
    stream_handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_attend_joined(
        reads, output, selected_positions, workspace, cache_ws_bytes, stream_handle,
    )


@_qsa_attend_joined_op.register_fake
def _fake_qsa_attend_joined(
    reads, keepalive, output, selected_positions, workspace, cache_ws_bytes, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::qsa_attend_joined_flags",
    mutates_args=("output", "selected_positions", "workspace", "proj_flags"),
)
def _qsa_attend_joined_flags_op(
    reads: list[torch.Tensor],
    keepalive: list[torch.Tensor],
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    workspace: torch.Tensor,
    proj_flags: list[torch.Tensor],
    cache_ws_bytes: int,
    handle: int,
    stream_handle: int,
) -> None:
    _SHARDED_CONTEXTS[handle].run_attend_joined(
        reads, output, selected_positions, workspace, cache_ws_bytes, stream_handle,
    )


@_qsa_attend_joined_flags_op.register_fake
def _fake_qsa_attend_joined_flags(
    reads, keepalive, output, selected_positions, workspace, proj_flags, cache_ws_bytes, handle, stream_handle,
):
    pass


def sharded_score_workspace_bytes(select_rows: int, context: int, device: torch.device) -> int | None:
    """Choose QSA score workspace size for a selection plan."""
    from hyperflare_recipes.components import sm103

    full = select_rows * (context // COMPRESS_RATIO) * 4
    if sm103.is_sm103(device):
        return max(full, DEFAULT_SCORE_WORKSPACE_BYTES)
    if select_rows >= 1024:
        return max(min(full, SM120_PREFILL_SCORE_WORKSPACE_BYTES), DEFAULT_SCORE_WORKSPACE_BYTES)
    return None


def isoindex_prefill_score_workspace_bytes(
    select_rows: int, context: int, *, z_param: float = 1.0
) -> int | None:
    """Size IsoIndex prefill scratch up to SM120's 520 MiB prefill workspace budget."""
    if select_rows <= DECODE_MAX_ROWS:
        return None
    max_groups = context // COMPRESS_RATIO
    # Matches b12x._scratch_layout: z_param > 3.0 disables the 32,768 candidate cap.
    max_cands = max_groups if float(z_param) > 3.0 else min(max_groups, 32768)
    needed = select_rows * (max_groups * 4 + max_cands * 12)
    default_prefill_bytes = 256 << 20
    if needed <= default_prefill_bytes:
        return None
    return min(needed, SM120_PREFILL_SCORE_WORKSPACE_BYTES)


def isoindex_group_fused_commit_supported(
    *,
    tokens: int,
    context: int,
    world_size: int,
    single_token_per_request: bool,
    z_param: float = 1.0,
) -> bool:
    """Return whether b12x commit_and_select_groups executes in a single slice for this shape."""
    if tokens <= 0 or tokens > DECODE_MAX_ROWS:
        return False
    if single_token_per_request:
        return True
    max_groups = (context // COMPRESS_RATIO) // world_size
    if max_groups <= 0:
        return False
    default_budget = DEFAULT_SCORE_WORKSPACE_BYTES if tokens <= 64 else (256 << 20)
    full_bytes = tokens * max_groups * 16
    max_cands = max_groups if (full_bytes <= default_budget or float(z_param) > 3.0) else min(max_groups, 32768)
    bytes_per_row = max_groups * 4 + max_cands * 12
    rows_fit = max(1, default_budget // bytes_per_row)
    return tokens <= rows_fit


class PreparedShardedQSA:
    """TP-sharded QSA selection (row-split for prefill, group-split for decode/verify)."""

    is_isoindex: bool = False
    native_strided_shard: bool = False
    isoindex_lsb_bits: int | None = None
    common_constant_names: tuple[str, ...] = _QSA_COMMON_CONSTANT_NAMES
    cache_mutable_fields: tuple[str, ...] = _CACHE_MUTABLE_FIELDS
    dynamic_fields: tuple[str, ...] = _FULL_DYNAMIC_FIELDS
    page_groups: int = COMPRESSED_PAGE_SIZE

    def __init__(
        self,
        attention,
        *,
        mode: str,
        rank: int,
        world_size: int,
        gather_runtime,
        coordinator,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        single_token_per_request: bool = False,
    ) -> None:
        if mode not in ("row", "group"):
            raise ValueError(f"unsupported QSA shard mode: {mode!r}")
        if world_size not in (2, 4) or not 0 <= rank < world_size:
            raise ValueError("sharded QSA selection requires TP2 or TP4")
        if mode == "group" and not 0 < attention.tokens <= DECODE_MAX_ROWS:
            raise ValueError(
                f"group-split QSA selection requires 1 <= tokens <= {DECODE_MAX_ROWS}, got {attention.tokens}"
            )
        self.attention = attention
        self.mode = mode
        self.rank = rank
        self.world_size = world_size
        self.tokens = attention.tokens
        self.q_heads = attention.q_heads
        self.device = attention.scratch.query.device
        self.plan = attention.plan
        self.is_isoindex = getattr(attention, "isoindex_enabled", False)
        self.isoindex_lsb_bits = getattr(attention, "isoindex_lsb_bits", None)
        self.isoindex_position_axes = (
            attention.isoindex_position_axes if self.is_isoindex else 3
        )
        self.cache_mutable_fields = (
            _ISOINDEX_CACHE_MUTABLE_FIELDS if self.is_isoindex else _CACHE_MUTABLE_FIELDS
        )
        self.common_constant_names = (
            _ISOINDEX_COMMON_CONSTANT_NAMES if self.is_isoindex else _QSA_COMMON_CONSTANT_NAMES
        )
        self.dynamic_fields = tuple(attention.dynamic()) if self.is_isoindex else _FULL_DYNAMIC_FIELDS
        self.has_iso_sentinels = self.is_isoindex and ("iso_request_ids" in self.dynamic_fields)
        self.single_token_per_request = bool(single_token_per_request)
        self.native_strided_shard = mode == "group" and self.is_isoindex
        self.selection_only = attention.sparse is not None
        # RoCE collectives must all be captured on one stream, so group-split QSA
        # runs serially on the main stream when gathering over RoCE.
        self.overlap = (
            mode == "group"
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and not _roce(gather_runtime)
        )
        self.stream = workspace.auxiliary_stream if self.overlap else None
        self.stream_handle = self.stream.cuda_stream if self.stream is not None else 0
        self.batch, self.table_width = attention.metadata.main_block_table.shape
        self.page_size = attention.state.main_k_cache.shape[1]
        self.page_groups = self.page_size // COMPRESS_RATIO
        self.context = self.table_width * self.page_size
        self.group_fused_commit = (
            mode == "group"
            and self.is_isoindex
            and self.isoindex_position_axes == 1
            and self.has_iso_sentinels
            and isoindex_group_fused_commit_supported(
                tokens=self.tokens,
                context=self.context,
                world_size=self.world_size,
                single_token_per_request=self.single_token_per_request,
                z_param=attention.isoindex_z,
            )
        )
        self.rank_tensor = persistent_copy(torch.tensor([rank], dtype=torch.int64, device=self.device))
        self.inactive_raw_slots = persistent_copy(
            torch.full((self.batch,), -1, dtype=torch.int64, device=self.device)
        )

        if mode == "row":
            if self.tokens % (ROW_BLOCK * world_size):
                raise ValueError("row-split QSA selection requires tokens divisible by 32 * world_size")
            self.local_rows = self.tokens // world_size
            self.select_context = self.context
            blocks = torch.arange(self.local_rows // ROW_BLOCK, dtype=torch.int64) * world_size + rank
            indices = (blocks[:, None] * ROW_BLOCK + torch.arange(ROW_BLOCK, dtype=torch.int64)[None, :]).reshape(-1)
            self.row_indices = persistent_copy(indices.to(self.device))
            select_table_width = self.table_width
            send_cols = PREFILL_GATHER_COLUMNS
        else:
            if self.table_width % world_size:
                raise ValueError("group-split QSA selection requires context pages divisible by world_size")
            self.local_rows = self.tokens
            self.select_context = self.context // world_size
            self.row_indices = None
            select_table_width = self.table_width // world_size
            send_cols = DECODE_GATHER_COLUMNS

        # Build selection-only plan with identical Caps/Query across all ranks.
        b12x_isoindex = b12x_isoindex_module() if self.is_isoindex else None
        pos_axes = attention.isoindex_position_axes if self.is_isoindex else 3
        common_select_caps = dict(
            device=self.device,
            max_batch=self.batch,
            kv_dtype=attention.state.main_k_cache.dtype,
            max_raw_state_slots=attention.state.raw_k_ring.shape[0],
            max_q_rows=self.local_rows,
            max_seq_len=self.select_context,
            num_main_cache_pages=attention.cache_page_capacity,
            num_compressed_cache_pages=attention.cache_page_capacity,
            main_page_size=self.page_size,
            compressed_page_size=self.page_groups,
            max_speculative_tokens=attention.plan.query.max_speculative_tokens,
            position_axes=pos_axes,
            q_heads=attention.q_heads,
            kv_heads=attention.kv_heads,
            mrope_sections=(11, 11, 10) if pos_axes == 3 else None,
            mrope_interleaved=(pos_axes == 3),
            rms_norm_eps=attention.module.config.rms_norm_eps,
            selected_forward_fp8=False,
        )
        if self.is_isoindex:
            iso_score_ws = (
                isoindex_prefill_score_workspace_bytes(
                    self.local_rows, self.select_context, z_param=attention.isoindex_z
                )
                if mode == "row"
                else None
            )
            iso_select_caps = (
                {**common_select_caps, "max_seq_len": self.context}
                if self.native_strided_shard
                else common_select_caps
            )
            select_caps = b12x_isoindex.Caps(
                **iso_select_caps,
                lsb_bits=self.isoindex_lsb_bits,
                z_param=attention.isoindex_z,
                single_token_per_request=self.single_token_per_request,
                page_shard_world=self.world_size if self.native_strided_shard else 1,
                score_workspace_bytes=iso_score_ws,
            )
        else:
            score_ws = sharded_score_workspace_bytes(self.local_rows, self.select_context, self.device)
            select_caps = qsa.Caps(**common_select_caps, score_workspace_bytes=score_ws)

        if mode == "row":
            ex_index_q = torch.zeros((self.local_rows, 4, 128), dtype=torch.bfloat16, device=self.device)
            ex_raw_k = torch.zeros((self.local_rows, 128), dtype=torch.bfloat16, device=self.device)
            ex_req = torch.full((self.local_rows,), -1, dtype=torch.int64, device=self.device)
            ex_pos = torch.full((self.local_rows,), -1, dtype=torch.int64, device=self.device)
            ex_rope = torch.full((self.local_rows, pos_axes), -1, dtype=torch.int64, device=self.device)
            ex_table = attention.metadata.compressed_block_table
            ex_main_table = attention.metadata.main_block_table
        else:
            ex_index_q = attention.index_query
            ex_raw_k = attention.index_key
            ex_req = attention.metadata.request_ids
            ex_pos = attention.metadata.query_positions
            ex_rope = (
                attention.metadata.rope_positions[:, :pos_axes]
                if self.is_isoindex and pos_axes == 1
                else attention.metadata.rope_positions
            )
            if self.native_strided_shard:
                ex_table = attention.metadata.compressed_block_table
                ex_main_table = attention.metadata.main_block_table
            else:
                ex_table = torch.full((self.batch, select_table_width), -1, dtype=torch.int32, device=self.device)
                ex_main_table = ex_table

        select_binding_kwargs = {
            **qsa_state_tensors(attention.state),
            "main_block_table": ex_main_table,
            "compressed_block_table": ex_table,
            "raw_state_slot_ids": (
                attention.binding_kwargs["raw_state_slot_ids"]
                if self.group_fused_commit
                else self.inactive_raw_slots
            ),
            "index_q_norm_weight": attention.binding_kwargs["index_q_norm_weight"],
            "index_k_norm_weight": attention.binding_kwargs["index_k_norm_weight"],
            "rope_cos": attention.binding_kwargs["rope_cos"],
            "rope_sin": attention.binding_kwargs["rope_sin"],
        }
        select_operands = {
            **select_binding_kwargs,
            "request_ids": ex_req,
            "rope_positions": ex_rope,
            "index_query": ex_index_q,
            "raw_index_key": ex_raw_k,
        }
        if self.is_isoindex:
            self.select_plan = b12x_isoindex.plan(
                select_caps,
                invocation=b12x_isoindex.invocation_from_tensors(select_caps, **select_operands),
                override=b12x_isoindex.IsoIndexConfig(backend="cutedsl", sparse_gqa_direct_kv_warps=2),
            )
            for key in ISOINDEX_SIDECAR_KEYS:
                select_binding_kwargs[key] = attention.binding_kwargs[key]
        else:
            # Pin sparse_gqa_direct_kv_warps since select_plan never executes sparse attention.
            self.select_plan = qsa.plan(
                select_caps,
                invocation=qsa.invocation_from_tensors(select_caps, **select_operands),
                override=qsa.QsaConfig(backend="cutedsl", sparse_gqa_direct_kv_warps=2),
            )
        # Preparation reuses slices of the transient QSAScratch buffers instead of allocating
        # per-layer persistent dummy tensors; runtime reuses slices of bindings["output"] and
        # bindings["selected_positions"], which run_select never writes.
        select_binding_kwargs.update(
            output=attention.scratch.attended[:self.local_rows],
            selected_positions=attention.scratch.selected_positions[:self.local_rows],
            k_descale=attention.binding_kwargs["k_descale"],
            v_descale=attention.binding_kwargs["v_descale"],
        )
        self.select_binding_kwargs = select_binding_kwargs
        self._select_dynamic_ex = {
            "query": attention.scratch.query[:self.local_rows],
            "index_query": ex_index_q,
            "raw_index_key": ex_raw_k,
            "request_ids": ex_req,
            "query_positions": ex_pos,
            "rope_positions": ex_rope,
            "sequence_lengths": attention.metadata.sequence_lengths,
            "query_start_loc": attention.metadata.query_start_loc,
            "num_accepted_tokens": attention.metadata.num_accepted_tokens,
            "is_prefilling": attention.metadata.is_prefilling,
        }
        self.select_workspace = workspace

        def prepare_select(materialized):
            storage = planned_scratch(materialized.scratch_specs(), workspace)
            binding = materialized.bind_for_preparation(
                scratch=storage,
                **resolve_qsa_binding_kwargs(self.select_binding_kwargs, self.isoindex_lsb_bits),
            )
            return PreparedCall(
                run=lambda: materialized.run_for_preparation(binding, **self._select_dynamic_ex),
                owners=prime_owners(workspace, storage, binding),
            )

        declare(session, (self.select_plan.request(name=f"{name}.select_shard", prepare_call=prepare_select),))

        def refresh_select():
            self.select_workspace = planned_scratch(self.select_plan.scratch_specs(), workspace)
            self.select_binding = bind_qsa_plan(
                self.select_plan,
                scratch=self.select_workspace,
                kwargs=self.select_binding_kwargs,
                isoindex_lsb_bits=self.isoindex_lsb_bits,
            )

        register_finalizer(session, refresh_select, workspace=workspace)

        # Prepare the AllGather collective for the sharded selection payload.
        send_ex = torch.zeros((self.local_rows, send_cols), dtype=torch.bfloat16, device=self.device)
        gathered_ex = torch.zeros((self.local_rows, send_cols * world_size), dtype=torch.bfloat16, device=self.device)
        self.gather = PreparedAllGather(
            send_ex, gathered_ex, runtime=gather_runtime,
            session=session, coordinator=coordinator, name=f"{name}.select_gather",
        )
        self.send_shape = (self.local_rows, send_cols)

        self.cache_read_names = tuple(
            name for name in attention.binding_kwargs
            if name not in (*self.cache_mutable_fields, "output", "selected_positions")
        )
        self.handle = next(_SHARDED_HANDLES)
        _SHARDED_CONTEXTS[self.handle] = self

    def rebind_pages_for_preparation(self, state) -> None:
        if self.select_binding_kwargs is None:
            return
        for name in state.PAGE_FIELDS:
            self.select_binding_kwargs[name] = getattr(state, name)
        self.select_binding = bind_qsa_plan(
            self.select_plan,
            scratch=self.select_workspace,
            kwargs=self.select_binding_kwargs,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )

    def functional(self, *, session):
        self.gather.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.select_workspace_bytes = self.select_workspace.numel()
        self.select_binding = self.select_binding_kwargs = self._select_dynamic_ex = None
        self.select_workspace = None

    def run_cache_only(self, reads, writes, workspace):
        count = len(self.cache_read_names)
        bindings = dict(zip(self.cache_read_names, reads[:count], strict=True))
        bindings.update(zip(self.cache_mutable_fields, writes, strict=True))
        bindings["output"] = reads[count]
        bindings["selected_positions"] = reads[count + 1]
        dynamic = dict(zip(self.dynamic_fields, reads[count + 2:], strict=True))
        binding = bind_qsa_plan(
            self.plan,
            scratch=workspace,
            kwargs=bindings,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        runner = b12x_isoindex_module() if self.is_isoindex else qsa
        runner.run(binding, **dynamic, cache_only=True)

    def run_select(self, reads, send, workspace):
        n_common = len(self.common_constant_names)
        common = dict(zip(self.common_constant_names, reads[:n_common], strict=True))
        tail = reads[n_common:]
        (
            main_table, comp_table, out_buf, sel_buf,
            index_query, request_ids, query_positions, rope_positions, sequence_lengths,
        ) = tail[:9]
        if len(tail) == 12:
            iso_req, iso_pos, iso_seq = tail[9:12]
        elif len(tail) == 9:
            iso_req = iso_pos = iso_seq = None
        else:
            raise ValueError(f"unexpected sharded QSA select_reads tail length: {len(tail)}")
        if index_query.ndim != 3 or index_query.shape[0] != self.local_rows:
            raise ValueError(
                f"sharded QSA selection requires index_query.shape[0] == {self.local_rows}, got {tuple(index_query.shape)}"
            )
        bind_kwargs = {
            **common,
            "main_block_table": main_table,
            "compressed_block_table": comp_table,
            "raw_state_slot_ids": self.inactive_raw_slots,
            "output": out_buf[:self.local_rows],
            "selected_positions": sel_buf[:self.local_rows],
        }
        binding = bind_qsa_plan(
            self.select_plan,
            scratch=workspace,
            kwargs=bind_kwargs,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        runner = b12x_isoindex_module() if self.is_isoindex else qsa
        select_extra = {}
        fused_pack = self.is_isoindex and self.mode == "group"
        direct_row_out = self.is_isoindex and self.mode == "row"
        if self.is_isoindex:
            select_extra["return_scores"] = self.mode == "group"
            if fused_pack:
                select_extra.update(
                    packed_out=send.view(torch.int32),
                    shard_rank=self.rank_tensor,
                    shard_page_groups=self.page_groups,
                    shard_world_size=self.world_size,
                )
            elif direct_row_out:
                select_extra["out_group_ids"] = send.view(torch.int32)
            if iso_req is not None:
                select_extra.update(
                    iso_request_ids=iso_req,
                    iso_query_positions=iso_pos,
                    iso_sequence_lengths=iso_seq,
                )
        selection = runner.select_groups(
            binding,
            index_query=index_query,
            request_ids=request_ids,
            query_positions=query_positions,
            rope_positions=rope_positions,
            sequence_lengths=sequence_lengths,
            **select_extra,
        )
        if self.mode == "row":
            if not direct_row_out:
                send.view(torch.int32).copy_(selection.group_ids)
        elif not fused_pack:
            _pack_group_candidates_kernel[(self.local_rows,)](
                selection.group_ids, selection.scores, send.view(torch.int32), self.rank_tensor,
                PAGE_GROUPS=self.page_groups, WORLD=self.world_size, TOPK=GROUP_BUDGET,
                num_warps=8,
            )

    def run_commit_and_select(self, reads, writes, send, workspace):
        count = len(self.cache_read_names)
        cache_bindings = dict(zip(self.cache_read_names, reads[:count], strict=True))
        full_comp_table = cache_bindings["compressed_block_table"]
        if self.native_strided_shard:
            (
                out_buf, sel_buf,
                index_query, raw_index_key, request_ids, query_positions, rope_positions,
                sequence_lengths, commit_qsl, is_prefilling,
                commit_iso_req, commit_iso_pos, commit_iso_seq, commit_iso_raw,
            ) = reads[count:]
            bind_kwargs = {
                **cache_bindings,
                **dict(zip(self.cache_mutable_fields, writes, strict=True)),
                "output": out_buf[:self.local_rows],
                "selected_positions": sel_buf[:self.local_rows],
            }
            binding = bind_qsa_plan(
                self.select_plan,
                scratch=workspace,
                kwargs=bind_kwargs,
                isoindex_lsb_bits=self.isoindex_lsb_bits,
            )
            b12x_isoindex_module().commit_and_select_groups(
                binding,
                index_query=index_query,
                raw_index_key=raw_index_key,
                request_ids=request_ids,
                query_positions=query_positions,
                rope_positions=rope_positions,
                sequence_lengths=sequence_lengths,
                commit_compressed_block_table=full_comp_table,
                commit_query_positions=query_positions,
                commit_sequence_lengths=sequence_lengths,
                is_prefilling=is_prefilling,
                iso_request_ids=commit_iso_req,
                iso_query_positions=commit_iso_pos,
                iso_sequence_lengths=commit_iso_seq,
                commit_iso_request_ids=commit_iso_req,
                commit_iso_query_positions=commit_iso_pos,
                commit_iso_sequence_lengths=commit_iso_seq,
                commit_iso_raw_state_slot_ids=commit_iso_raw,
                return_scores=True,
                query_start_loc=None if self.single_token_per_request else commit_qsl,
                packed_out=send.view(torch.int32),
                shard_rank=self.rank_tensor,
                shard_page_groups=self.page_groups,
                shard_world_size=self.world_size,
            )
            return
        (
            half_table, out_buf, sel_buf,
            index_query, raw_index_key, request_ids, local_pos, rope_positions, local_seq_len,
            iso_req, iso_pos, iso_seq,
            commit_pos, commit_seq_len, commit_qsl, is_prefilling,
            commit_iso_req, commit_iso_pos, commit_iso_seq, commit_iso_raw,
        ) = reads[count:]
        bind_kwargs = {
            **cache_bindings,
            **dict(zip(self.cache_mutable_fields, writes, strict=True)),
            "main_block_table": half_table,
            "compressed_block_table": half_table,
            "output": out_buf[:self.local_rows],
            "selected_positions": sel_buf[:self.local_rows],
        }
        binding = bind_qsa_plan(
            self.select_plan,
            scratch=workspace,
            kwargs=bind_kwargs,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        b12x_isoindex_module().commit_and_select_groups(
            binding,
            index_query=index_query,
            raw_index_key=raw_index_key,
            request_ids=request_ids,
            query_positions=local_pos,
            rope_positions=rope_positions,
            sequence_lengths=local_seq_len,
            commit_compressed_block_table=full_comp_table,
            commit_query_positions=commit_pos,
            commit_sequence_lengths=commit_seq_len,
            is_prefilling=is_prefilling,
            iso_request_ids=iso_req,
            iso_query_positions=iso_pos,
            iso_sequence_lengths=iso_seq,
            commit_iso_request_ids=commit_iso_req,
            commit_iso_query_positions=commit_iso_pos,
            commit_iso_sequence_lengths=commit_iso_seq,
            commit_iso_raw_state_slot_ids=commit_iso_raw,
            return_scores=True,
            query_start_loc=None if self.single_token_per_request else commit_qsl,
            packed_out=send.view(torch.int32),
            shard_rank=self.rank_tensor,
            shard_page_groups=self.page_groups,
            shard_world_size=self.world_size,
        )

    def run_attend(self, reads, output, workspace):
        n_common = len(self.common_constant_names)
        common = dict(zip(self.common_constant_names, reads[:n_common], strict=True))
        (
            main_table, comp_table, raw_slots, selected_positions,
            query, request_ids, query_positions,
        ) = reads[n_common:]
        bind_kwargs = {
            **common,
            "main_block_table": main_table,
            "compressed_block_table": comp_table,
            "raw_state_slot_ids": raw_slots,
            "output": output,
            "selected_positions": selected_positions,
        }
        binding = bind_qsa_plan(
            self.plan,
            scratch=workspace,
            kwargs=bind_kwargs,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        attend = b12x_isoindex_module().run_sharded_attention if self.is_isoindex else _run_attention
        attend(binding, query=query, request_ids=request_ids, query_positions=query_positions)

    def run_group_select_async(
        self, source, projected_index_read, cache_reads, cache_writes, select_reads,
        aux_workspace, aux_buffers, selected_positions,
        proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
        cache_ws_bytes, stream_handle, *, proj_flags=(), proj_flag_indices=None,
    ):
        from hyperflare_recipes.components import sm103_projection

        main = torch.cuda.current_stream(aux_workspace.device)
        auxiliary = torch.cuda.ExternalStream(stream_handle, device=aux_workspace.device)
        # Always synchronize the fork after all metadata and temporary allocations exist on main,
        # preventing Inductor from sinking metadata writes or buffer reuses past the fork.
        auxiliary.wait_stream(main)
        n_common = len(self.common_constant_names)
        common_constants = list(select_reads[:n_common])
        (
            comp_table, out_buf, request_ids, query_positions,
            rope_positions, sequence_lengths,
        ) = select_reads[n_common:]
        projected_index = proj_outputs[1] if proj_plans else projected_index_read
        index_query = projected_index[:, :512].view(self.tokens, 4, 128)
        raw_index_key = projected_index[:, 512:]
        count = len(self.cache_read_names)
        dummy_query = cache_reads[count]
        full_cache_reads = (
            list(cache_reads[:count])
            + [out_buf, selected_positions, dummy_query, index_query, raw_index_key]
            + list(cache_reads[count + 1:])
        )
        if self.native_strided_shard:
            send, gathered = aux_buffers[:2]
            with torch.cuda.stream(auxiliary):
                if proj_plans:
                    aux_flags = (
                        None
                        if not proj_flag_indices or proj_flag_indices[1] < 0
                        else proj_flags[proj_flag_indices[1]]
                    )
                    aux_extra = {} if aux_flags is None else {"flags": aux_flags}
                    sm103_projection.packed_out_workspace(
                        source, proj_values[1], proj_scales[1], None, None, proj_outputs[1],
                        proj_workspaces[1], "none", None, proj_plans[1], "any", **aux_extra,
                    )
                if not self.group_fused_commit:
                    self.run_cache_only(full_cache_reads, cache_writes, aux_workspace[:cache_ws_bytes])
                dyn = dict(zip(self.dynamic_fields, full_cache_reads[count + 2:], strict=True))
                if self.group_fused_commit:
                    fused_reads = list(cache_reads[:count]) + [
                        out_buf, selected_positions,
                        index_query, raw_index_key, request_ids, query_positions, rope_positions,
                        sequence_lengths, dyn["query_start_loc"], dyn["is_prefilling"],
                        dyn["iso_request_ids"], dyn["iso_query_positions"],
                        dyn["iso_sequence_lengths"], dyn["iso_raw_state_slot_ids"],
                    ]
                    self.run_commit_and_select(
                        fused_reads,
                        cache_writes,
                        send,
                        aux_workspace[:self.select_workspace_bytes],
                    )
                else:
                    cache_bindings = dict(zip(self.cache_read_names, cache_reads[:count], strict=True))
                    select_call_reads = common_constants + [
                        cache_bindings["main_block_table"], comp_table, out_buf, selected_positions,
                        index_query, request_ids, query_positions, rope_positions, sequence_lengths,
                    ]
                    if self.has_iso_sentinels:
                        select_call_reads.extend((
                            dyn["iso_request_ids"], dyn["iso_query_positions"], dyn["iso_sequence_lengths"],
                        ))
                    self.run_select(
                        select_call_reads,
                        send,
                        aux_workspace[:self.select_workspace_bytes],
                    )
                self.gather.run_eager(send, gathered)
                if self.world_size == 2:
                    _merge_and_expand_isoindex_2_kernel[(self.tokens,)](
                        gathered.view(torch.int32), request_ids, query_positions, sequence_lengths,
                        selected_positions, selected_positions.stride(0),
                        BATCH=self.batch, TOPK=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                        SELECTION_WIDTH=SELECTION_WIDTH, num_warps=8,
                    )
                else:
                    merged_ids = aux_buffers[-1]
                    _merge_group_candidates_n_kernel[(self.tokens,)](
                        gathered.view(torch.int32), merged_ids, WORLD=self.world_size, TOPK=GROUP_BUDGET,
                        num_warps=16,
                    )
                    _expand_isoindex_groups_kernel[(self.tokens,)](
                        merged_ids, request_ids, query_positions, sequence_lengths, selected_positions,
                        merged_ids.stride(0), selected_positions.stride(0),
                        BATCH=self.batch, GROUP_BUDGET=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                        SELECTION_WIDTH=SELECTION_WIDTH, BLOCK_W=triton.next_power_of_2(SELECTION_WIDTH),
                        num_warps=8,
                    )
            if proj_plans:
                main_flags = (
                    None
                    if not proj_flag_indices or proj_flag_indices[0] < 0
                    else proj_flags[proj_flag_indices[0]]
                )
                main_extra = {} if main_flags is None else {"flags": main_flags}
                sm103_projection.packed_out_workspace(
                    source, proj_values[0], proj_scales[0], None, None, proj_outputs[0],
                    proj_workspaces[0], "none", None, proj_plans[0], "any", **main_extra,
                )
            return
        half_table, local_pos, local_seq_len, global_eligible, send, gathered = aux_buffers[:6]
        half_width = self.table_width // self.world_size
        block_t = 256
        tiles = triton.cdiv(half_width, block_t)
        with torch.cuda.stream(auxiliary):
            if proj_plans:
                aux_flags = (
                    None
                    if not proj_flag_indices or proj_flag_indices[1] < 0
                    else proj_flags[proj_flag_indices[1]]
                )
                aux_extra = {} if aux_flags is None else {"flags": aux_flags}
                sm103_projection.packed_out_workspace(
                    source, proj_values[1], proj_scales[1], None, None, proj_outputs[1],
                    proj_workspaces[1], "none", None, proj_plans[1], "any", **aux_extra,
                )
            if not self.group_fused_commit:
                self.run_cache_only(full_cache_reads, cache_writes, aux_workspace[:cache_ws_bytes])
            if self.is_isoindex:
                iso_req, iso_pos, iso_seq = aux_buffers[6:9]
            else:
                iso_req, iso_pos, iso_seq = local_pos, local_pos, local_seq_len
            _prepare_group_inputs_kernel[(self.batch * tiles + 1,)](
                comp_table, half_table, request_ids, query_positions, sequence_lengths,
                self.rank_tensor, local_pos, local_seq_len, global_eligible,
                iso_req, iso_pos, iso_seq,
                comp_table.stride(0), half_table.stride(0),
                HALF_WIDTH=half_width, TILES=tiles, BATCH=self.batch, ROWS=self.tokens,
                BLOCK_T=block_t, BLOCK_R=triton.next_power_of_2(self.tokens),
                BLOCK_B=triton.next_power_of_2(self.batch),
                PAGE_GROUPS=self.page_groups, WORLD=self.world_size,
                EMIT_ISO_SENTINELS=self.is_isoindex, num_warps=4,
            )
            if self.group_fused_commit:
                dyn = dict(zip(self.dynamic_fields, full_cache_reads[count + 2:], strict=True))
                fused_reads = list(cache_reads[:count]) + [
                    half_table, out_buf, selected_positions,
                    index_query, raw_index_key, request_ids, local_pos, rope_positions, local_seq_len,
                    iso_req, iso_pos, iso_seq,
                    query_positions, sequence_lengths, dyn["query_start_loc"], dyn["is_prefilling"],
                    dyn["iso_request_ids"], dyn["iso_query_positions"],
                    dyn["iso_sequence_lengths"], dyn["iso_raw_state_slot_ids"],
                ]
                self.run_commit_and_select(
                    fused_reads,
                    cache_writes,
                    send,
                    aux_workspace[:self.select_workspace_bytes],
                )
            else:
                select_call_reads = common_constants + [
                    half_table, half_table, out_buf, selected_positions,
                    index_query, request_ids, local_pos, rope_positions, local_seq_len,
                ]
                if self.is_isoindex:
                    select_call_reads.extend((iso_req, iso_pos, iso_seq))
                self.run_select(
                    select_call_reads,
                    send,
                    aux_workspace[:self.select_workspace_bytes],
                )
            self.gather.run_eager(send, gathered)
            if self.world_size == 2:
                _merge_and_expand_group_candidates_2_kernel[(self.tokens,)](
                    gathered.view(torch.int32), global_eligible, request_ids,
                    query_positions, selected_positions, selected_positions.stride(0),
                    TOPK=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO, SELECTION_WIDTH=SELECTION_WIDTH,
                    num_warps=8,
                )
            else:
                merged_ids = aux_buffers[-1]
                _merge_group_candidates_n_kernel[(self.tokens,)](
                    gathered.view(torch.int32), merged_ids, WORLD=self.world_size, TOPK=GROUP_BUDGET,
                    num_warps=16,
                )
                _expand_groups_kernel[(self.tokens,)](
                    merged_ids, global_eligible, request_ids, query_positions, selected_positions,
                    merged_ids.stride(0), selected_positions.stride(0),
                    GROUP_BUDGET=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                    SELECTION_WIDTH=SELECTION_WIDTH, BLOCK_W=triton.next_power_of_2(SELECTION_WIDTH),
                    num_warps=8,
                )
        if proj_plans:
            main_flags = (
                None
                if not proj_flag_indices or proj_flag_indices[0] < 0
                else proj_flags[proj_flag_indices[0]]
            )
            main_extra = {} if main_flags is None else {"flags": main_flags}
            sm103_projection.packed_out_workspace(
                source, proj_values[0], proj_scales[0], None, None, proj_outputs[0],
                proj_workspaces[0], "none", None, proj_plans[0], "any", **main_extra,
            )

    def run_attend_joined(self, reads, output, selected_positions, workspace, cache_ws_bytes, stream_handle):
        main = torch.cuda.current_stream(output.device)
        main.wait_stream(torch.cuda.ExternalStream(stream_handle, device=output.device))
        if not self.selection_only:
            full_reads = [*reads[:-3], selected_positions, *reads[-3:]]
            self.run_attend(full_reads, output, workspace[:cache_ws_bytes])

    def start_group_selection(
        self, source, projected_index, metadata, constants, full_workspace_bytes,
        *, parallel_projections=None,
    ):
        device = source.device
        attended = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=device)
        selected = torch.empty((self.tokens, SELECTION_WIDTH), dtype=torch.int32, device=device)
        # Transient query buffer satisfies b12x cache_only's non-aliasing ABI check without touching qkv_proj.
        dummy_query = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=device)
        if parallel_projections is not None:
            proj_outputs, proj_workspaces = parallel_projections.allocate_runtime(source)
            proj_values = parallel_projections.values
            proj_scales = parallel_projections.scales
            proj_plans = parallel_projections.plans
            proj_flags = list(getattr(parallel_projections, "flag_tensors", ()))
            proj_flag_indices = list(getattr(parallel_projections, "flag_indices", ()))
            projected_qkv, projected_index_live = proj_outputs[0], proj_outputs[1]
            projected_index_read = None
        else:
            proj_values = []
            proj_scales = []
            proj_outputs = []
            proj_workspaces = []
            proj_plans = []
            proj_flags = []
            proj_flag_indices = []
            projected_qkv = None
            projected_index_live = projected_index
            projected_index_read = projected_index
        bindings = {
            **constants,
            "main_block_table": metadata.main_block_table,
            "compressed_block_table": metadata.compressed_block_table,
            "raw_state_slot_ids": metadata.raw_state_slot_ids,
        }
        rope_positions = (
            metadata.rope_positions[:, :1]
            if self.is_isoindex and self.isoindex_position_axes == 1
            else metadata.rope_positions
        )
        iso_cache_tail = (
            [
                metadata.iso_request_ids,
                metadata.iso_query_positions,
                metadata.iso_sequence_lengths,
                metadata.iso_raw_state_slot_ids,
            ]
            if self.has_iso_sentinels
            else []
        )
        cache_reads = (
            [bindings[name] for name in self.cache_read_names]
            + [
                dummy_query,
                metadata.request_ids,
                metadata.query_positions,
                rope_positions,
                metadata.sequence_lengths,
                metadata.query_start_loc,
                metadata.num_accepted_tokens,
                metadata.is_prefilling,
                *iso_cache_tail,
            ]
        )
        cache_writes = [bindings[name] for name in self.cache_mutable_fields]
        common_constants = [bindings[name] for name in self.common_constant_names]
        select_reads = common_constants + [
            metadata.compressed_block_table, attended,
            metadata.request_ids, metadata.query_positions, rope_positions,
            metadata.sequence_lengths,
        ]
        aux_workspace = torch.empty(
            max(full_workspace_bytes, self.select_workspace_bytes), dtype=torch.uint8, device=device
        )
        if self.native_strided_shard:
            aux_buffers = [
                torch.empty(self.send_shape, dtype=torch.bfloat16, device=device),
                torch.empty((self.local_rows, self.send_shape[1] * self.world_size), dtype=torch.bfloat16, device=device),
            ]
        else:
            half_width = self.table_width // self.world_size
            aux_buffers = [
                torch.empty((self.batch, half_width), dtype=torch.int32, device=device),
                torch.empty_like(metadata.query_positions),
                torch.empty_like(metadata.sequence_lengths),
                torch.empty((self.tokens,), dtype=torch.int32, device=device),
                torch.empty(self.send_shape, dtype=torch.bfloat16, device=device),
                torch.empty((self.local_rows, self.send_shape[1] * self.world_size), dtype=torch.bfloat16, device=device),
            ]
            if self.is_isoindex:
                aux_buffers.extend((
                    torch.empty((self.tokens,), dtype=torch.int64, device=device),
                    torch.empty((self.tokens,), dtype=torch.int64, device=device),
                    torch.empty((self.batch + 1,), dtype=torch.int32, device=device),
                ))
        if self.world_size != 2:
            aux_buffers.append(torch.empty((self.tokens, GROUP_BUDGET), dtype=torch.int32, device=device))
        if proj_flags:
            _qsa_group_select_async_flags_op(
                source, projected_index_read, cache_reads, cache_writes, select_reads,
                aux_workspace, aux_buffers, selected,
                proj_values, proj_scales, proj_outputs, proj_workspaces, proj_flags, proj_flag_indices, proj_plans,
                full_workspace_bytes, self.handle, self.stream_handle,
            )
        else:
            _qsa_group_select_async_op(
                source, projected_index_read, cache_reads, cache_writes, select_reads,
                aux_workspace, aux_buffers, selected,
                proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
                full_workspace_bytes, self.handle, self.stream_handle,
            )
        keepalive = [
            source,
            projected_index_live,
            dummy_query,
            rope_positions,
            metadata.sequence_lengths,
            metadata.query_start_loc,
            metadata.num_accepted_tokens,
            metadata.is_prefilling,
            *iso_cache_tail,
            *proj_workspaces,
            *aux_buffers,
        ]
        return projected_qkv, (attended, selected, aux_workspace, common_constants, keepalive, proj_flags)

    def finish_group_selection(self, pending, query, metadata, full_workspace_bytes):
        attended, selected, aux_workspace, common_constants, keepalive, proj_flags = pending
        attend_reads = common_constants + [
            metadata.main_block_table, metadata.compressed_block_table,
            metadata.raw_state_slot_ids,
            query, metadata.request_ids, metadata.query_positions,
        ]
        if proj_flags:
            _qsa_attend_joined_flags_op(
                attend_reads, keepalive, attended, selected, aux_workspace, proj_flags,
                full_workspace_bytes, self.handle, self.stream_handle,
            )
        else:
            _qsa_attend_joined_op(
                attend_reads, keepalive, attended, selected, aux_workspace,
                full_workspace_bytes, self.handle, self.stream_handle,
            )
        return attended, selected

    def select_row_runtime(self, source, bindings, dynamic, full_workspace_bytes):
        """Run local row-split cache update and representative selection before AllGather."""
        if self.mode != "row":
            raise ValueError("select_row_runtime requires row-split QSA sharding")
        device = source.device
        cache_workspace = torch.empty(full_workspace_bytes, dtype=torch.uint8, device=device)
        cache_reads = (
            [bindings[name] for name in self.cache_read_names]
            + [bindings["output"], bindings["selected_positions"]]
            + [dynamic[name] for name in self.dynamic_fields]
        )
        cache_writes = [bindings[name] for name in self.cache_mutable_fields]
        _qsa_cache_only_op(source, cache_reads, cache_writes, cache_workspace, self.handle)
        del cache_workspace

        common_constants = [bindings[name] for name in self.common_constant_names]
        index_q = dynamic["index_query"]
        rope = dynamic["rope_positions"]
        if (
            device.type == "cuda"
            and index_q.ndim == 3
            and index_q.shape[1:] == (4, 128)
            and index_q.stride(1) == 128
            and index_q.stride(2) == 1
        ):
            local_index_q = torch.empty((self.local_rows, 4, 128), dtype=index_q.dtype, device=device)
            local_req = torch.empty((self.local_rows,), dtype=dynamic["request_ids"].dtype, device=device)
            local_pos = torch.empty((self.local_rows,), dtype=dynamic["query_positions"].dtype, device=device)
            rope_axes = int(rope.shape[1])
            local_rope = torch.empty((self.local_rows, rope_axes), dtype=rope.dtype, device=device)
            if self.has_iso_sentinels:
                iso_req_in = dynamic["iso_request_ids"]
                iso_pos_in = dynamic["iso_query_positions"]
                local_iso_req = torch.empty((self.local_rows,), dtype=iso_req_in.dtype, device=device)
                local_iso_pos = torch.empty((self.local_rows,), dtype=iso_pos_in.dtype, device=device)
            else:
                iso_req_in = dynamic["request_ids"]
                iso_pos_in = dynamic["query_positions"]
                local_iso_req = local_req
                local_iso_pos = local_pos
            _launch(
                _gather_row_split_inputs_kernel,
                (self.local_rows,),
                (
                    index_q, dynamic["request_ids"], dynamic["query_positions"], rope,
                    iso_req_in, iso_pos_in, self.rank_tensor,
                    local_index_q, local_req, local_pos, local_rope, local_iso_req, local_iso_pos,
                    index_q.stride(0), rope.stride(0), rope.stride(1),
                ),
                ROW_BLOCK=ROW_BLOCK, WORLD=self.world_size,
                AXES=rope_axes, HAS_ISO_SENTINELS=self.has_iso_sentinels,
                num_warps=4,
            )
        else:
            local_index_q = index_q.index_select(0, self.row_indices)
            local_req = dynamic["request_ids"].index_select(0, self.row_indices)
            local_pos = dynamic["query_positions"].index_select(0, self.row_indices)
            local_rope = rope.index_select(0, self.row_indices)
            if self.has_iso_sentinels:
                local_iso_req = dynamic["iso_request_ids"].index_select(0, self.row_indices)
                local_iso_pos = dynamic["iso_query_positions"].index_select(0, self.row_indices)
        select_workspace = torch.empty(self.select_workspace_bytes, dtype=torch.uint8, device=device)
        send = torch.empty(self.send_shape, dtype=torch.bfloat16, device=device)
        select_reads = common_constants + [
            bindings["main_block_table"], bindings["compressed_block_table"],
            bindings["output"], bindings["selected_positions"],
            local_index_q, local_req, local_pos, local_rope, dynamic["sequence_lengths"],
        ]
        if self.has_iso_sentinels:
            select_reads.extend((local_iso_req, local_iso_pos, dynamic["iso_sequence_lengths"]))
        _qsa_select_sharded_op(select_reads, send, select_workspace, self.handle)
        del select_workspace
        return common_constants, send

    def gather_row_runtime(self, send, *, gather_dependencies=()):
        """Gather row-split selected group IDs across tensor-parallel ranks."""
        if self.mode != "row":
            raise ValueError("gather_row_runtime requires row-split QSA sharding")
        return self.gather(send, dependencies=gather_dependencies)

    def attend_row_runtime(self, bindings, dynamic, common_constants, gathered, full_workspace_bytes):
        """Expand gathered group IDs into token positions and run sparse attention."""
        if self.mode != "row":
            raise ValueError("attend_row_runtime requires row-split QSA sharding")
        device = gathered.device
        selected_positions = bindings["selected_positions"]
        gathered_ids = gathered.view(torch.int32)
        _launch(
            _expand_row_split_groups_kernel,
            (self.tokens,),
            (
                gathered_ids, dynamic["request_ids"], dynamic["query_positions"],
                dynamic["sequence_lengths"], selected_positions,
                gathered_ids.stride(0), selected_positions.stride(0),
            ),
            BATCH=self.batch, WORLD=self.world_size, ROW_BLOCK=ROW_BLOCK,
            GROUP_BUDGET=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
            SELECTION_WIDTH=SELECTION_WIDTH,
            num_warps=8,
        )
        if not self.selection_only:
            attend_workspace = torch.empty(full_workspace_bytes, dtype=torch.uint8, device=device)
            attend_reads = common_constants + [
                bindings["main_block_table"], bindings["compressed_block_table"],
                bindings["raw_state_slot_ids"], selected_positions,
                dynamic["query"], dynamic["request_ids"], dynamic["query_positions"],
            ]
            _qsa_attend_selected_op(attend_reads, bindings["output"], attend_workspace, self.handle)

    def finish_row_runtime(self, bindings, dynamic, common_constants, send, full_workspace_bytes, *,
                           gather_dependencies=()):
        """Gather row-split group IDs, expand positions, and run sparse attention."""
        gathered = self.gather_row_runtime(send, gather_dependencies=gather_dependencies)
        self.attend_row_runtime(bindings, dynamic, common_constants, gathered, full_workspace_bytes)

    def __call__(self, source, bindings, dynamic, full_workspace_bytes):
        if self.mode == "row":
            common_constants, send = self.select_row_runtime(source, bindings, dynamic, full_workspace_bytes)
            self.finish_row_runtime(bindings, dynamic, common_constants, send, full_workspace_bytes)
            return

        device = source.device
        # 1) Update replicated compressed_k_cache and raw_k_ring on all ranks
        # (fused with query Prep inside commit_and_select_groups for single-token IsoIndex).
        cache_writes = [bindings[name] for name in self.cache_mutable_fields]
        if not self.group_fused_commit:
            # Keep cache_workspace, select_workspace, and attend_workspace disjoint in lifetime
            # so the CUDA graph pool reuses one buffer instead of holding them simultaneously.
            cache_workspace = torch.empty(full_workspace_bytes, dtype=torch.uint8, device=device)
            cache_reads = (
                [bindings[name] for name in self.cache_read_names]
                + [bindings["output"], bindings["selected_positions"]]
                + [dynamic[name] for name in self.dynamic_fields]
            )
            _qsa_cache_only_op(source, cache_reads, cache_writes, cache_workspace, self.handle)
            del cache_workspace

        # 2) Prepare rank-local selection inputs without rank-dependent Dynamo guards.
        common_constants = [bindings[name] for name in self.common_constant_names]
        local_index_q = dynamic["index_query"]
        local_req = dynamic["request_ids"]
        local_rope = dynamic["rope_positions"]
        if self.native_strided_shard:
            select_workspace = torch.empty(self.select_workspace_bytes, dtype=torch.uint8, device=device)
            send = torch.empty(self.send_shape, dtype=torch.bfloat16, device=device)
            if self.group_fused_commit:
                fused_reads = [bindings[name] for name in self.cache_read_names] + [
                    bindings["output"], bindings["selected_positions"],
                    local_index_q, dynamic["raw_index_key"], local_req, dynamic["query_positions"],
                    local_rope, dynamic["sequence_lengths"],
                    dynamic["query_start_loc"], dynamic["is_prefilling"],
                    dynamic["iso_request_ids"], dynamic["iso_query_positions"],
                    dynamic["iso_sequence_lengths"], dynamic["iso_raw_state_slot_ids"],
                ]
                _qsa_commit_and_select_sharded_op(
                    source, fused_reads, cache_writes, send, select_workspace, self.handle
                )
            else:
                select_reads = common_constants + [
                    bindings["main_block_table"], bindings["compressed_block_table"],
                    bindings["output"], bindings["selected_positions"],
                    local_index_q, local_req, dynamic["query_positions"], local_rope,
                    dynamic["sequence_lengths"],
                ]
                if self.has_iso_sentinels:
                    select_reads.extend((
                        dynamic["iso_request_ids"], dynamic["iso_query_positions"],
                        dynamic["iso_sequence_lengths"],
                    ))
                _qsa_select_sharded_op(select_reads, send, select_workspace, self.handle)
            del select_workspace

            gathered = self.gather(send)
            selected_positions = bindings["selected_positions"]
            if self.world_size == 2:
                _launch(
                    _merge_and_expand_isoindex_2_kernel,
                    (self.tokens,),
                    (
                        gathered.view(torch.int32), dynamic["request_ids"],
                        dynamic["query_positions"], dynamic["sequence_lengths"],
                        selected_positions, selected_positions.stride(0),
                    ),
                    BATCH=self.batch, TOPK=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                    SELECTION_WIDTH=SELECTION_WIDTH, num_warps=8,
                )
            else:
                merged_ids = torch.empty((self.tokens, GROUP_BUDGET), dtype=torch.int32, device=device)
                _launch(
                    _merge_group_candidates_n_kernel,
                    (self.tokens,),
                    (gathered.view(torch.int32), merged_ids),
                    WORLD=self.world_size, TOPK=GROUP_BUDGET, num_warps=16,
                )
                _launch(
                    _expand_isoindex_groups_kernel,
                    (self.tokens,),
                    (
                        merged_ids, dynamic["request_ids"], dynamic["query_positions"],
                        dynamic["sequence_lengths"], selected_positions,
                        merged_ids.stride(0), selected_positions.stride(0),
                    ),
                    BATCH=self.batch, GROUP_BUDGET=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                    SELECTION_WIDTH=SELECTION_WIDTH, BLOCK_W=triton.next_power_of_2(SELECTION_WIDTH),
                    num_warps=8,
                )
            if not self.selection_only:
                attend_workspace = torch.empty(full_workspace_bytes, dtype=torch.uint8, device=device)
                attend_reads = common_constants + [
                    bindings["main_block_table"], bindings["compressed_block_table"],
                    bindings["raw_state_slot_ids"], selected_positions,
                    dynamic["query"], dynamic["request_ids"], dynamic["query_positions"],
                ]
                _qsa_attend_selected_op(attend_reads, bindings["output"], attend_workspace, self.handle)
            return

        half_width = self.table_width // self.world_size
        half_table = torch.empty((self.batch, half_width), dtype=torch.int32, device=device)
        local_pos = torch.empty_like(dynamic["query_positions"])
        local_seq_len = torch.empty_like(dynamic["sequence_lengths"])
        global_eligible = torch.empty((self.tokens,), dtype=torch.int32, device=device)
        if self.is_isoindex:
            iso_req = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            iso_pos = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            iso_seq_len = torch.empty((self.batch + 1,), dtype=torch.int32, device=device)
        else:
            iso_req, iso_pos, iso_seq_len = local_pos, local_pos, local_seq_len
        block_t = 256
        tiles = triton.cdiv(half_width, block_t)
        _launch(
            _prepare_group_inputs_kernel,
            (self.batch * tiles + 1,),
            (
                bindings["compressed_block_table"], half_table,
                dynamic["request_ids"], dynamic["query_positions"], dynamic["sequence_lengths"],
                self.rank_tensor, local_pos, local_seq_len, global_eligible,
                iso_req, iso_pos, iso_seq_len,
                bindings["compressed_block_table"].stride(0), half_table.stride(0),
            ),
            HALF_WIDTH=half_width, TILES=tiles, BATCH=self.batch, ROWS=self.tokens,
            BLOCK_T=block_t, BLOCK_R=triton.next_power_of_2(self.tokens),
            BLOCK_B=triton.next_power_of_2(self.batch),
            PAGE_GROUPS=self.page_groups, WORLD=self.world_size,
            EMIT_ISO_SENTINELS=self.is_isoindex, num_warps=4,
        )
        main_table = half_table
        comp_table = half_table

        # 3) Run rank-local scoring & top-k selection on select_plan.
        select_workspace = torch.empty(self.select_workspace_bytes, dtype=torch.uint8, device=device)
        send = torch.empty(self.send_shape, dtype=torch.bfloat16, device=device)
        if self.group_fused_commit:
            fused_reads = [bindings[name] for name in self.cache_read_names] + [
                half_table, bindings["output"], bindings["selected_positions"],
                local_index_q, dynamic["raw_index_key"], local_req, local_pos, local_rope, local_seq_len,
                iso_req, iso_pos, iso_seq_len,
                dynamic["query_positions"], dynamic["sequence_lengths"],
                dynamic["query_start_loc"], dynamic["is_prefilling"],
                dynamic["iso_request_ids"], dynamic["iso_query_positions"],
                dynamic["iso_sequence_lengths"], dynamic["iso_raw_state_slot_ids"],
            ]
            _qsa_commit_and_select_sharded_op(
                source, fused_reads, cache_writes, send, select_workspace, self.handle
            )
        else:
            select_reads = common_constants + [
                main_table, comp_table, bindings["output"], bindings["selected_positions"],
                local_index_q, local_req, local_pos, local_rope, local_seq_len,
            ]
            if self.is_isoindex:
                select_reads.extend((iso_req, iso_pos, iso_seq_len))
            _qsa_select_sharded_op(select_reads, send, select_workspace, self.handle)
        del select_workspace

        # 4) Gather sharded selection across TP ranks.
        gathered = self.gather(send)

        # 5) Expand gathered groups into selected_positions [tokens, 2051].
        selected_positions = bindings["selected_positions"]
        if self.world_size == 2:
            _launch(
                _merge_and_expand_group_candidates_2_kernel,
                (self.tokens,),
                (
                    gathered.view(torch.int32), global_eligible, dynamic["request_ids"],
                    dynamic["query_positions"], selected_positions, selected_positions.stride(0),
                ),
                TOPK=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO, SELECTION_WIDTH=SELECTION_WIDTH,
                num_warps=8,
            )
        else:
            merged_ids = torch.empty((self.tokens, GROUP_BUDGET), dtype=torch.int32, device=device)
            _launch(
                _merge_group_candidates_n_kernel,
                (self.tokens,),
                (gathered.view(torch.int32), merged_ids),
                WORLD=self.world_size, TOPK=GROUP_BUDGET, num_warps=16,
            )
            _launch(
                _expand_groups_kernel,
                (self.tokens,),
                (
                    merged_ids, global_eligible, dynamic["request_ids"],
                    dynamic["query_positions"], selected_positions,
                    merged_ids.stride(0), selected_positions.stride(0),
                ),
                GROUP_BUDGET=GROUP_BUDGET, COMPRESS_RATIO=COMPRESS_RATIO,
                SELECTION_WIDTH=SELECTION_WIDTH, BLOCK_W=triton.next_power_of_2(SELECTION_WIDTH),
                num_warps=8,
            )

        # 6) Run rank-local sparse attention (skipped when SM103 Triton sparse attention handles it).
        if not self.selection_only:
            attend_workspace = torch.empty(full_workspace_bytes, dtype=torch.uint8, device=device)
            attend_reads = common_constants + [
                bindings["main_block_table"], bindings["compressed_block_table"],
                bindings["raw_state_slot_ids"], selected_positions,
                dynamic["query"], dynamic["request_ids"], dynamic["query_positions"],
            ]
            _qsa_attend_selected_op(attend_reads, bindings["output"], attend_workspace, self.handle)
