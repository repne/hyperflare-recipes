# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep QSA and IsoIndex selector execution beside QKV production through forward compilation."""

import itertools
import weakref

import torch
from b12x.attention import isoindex as b12x_isoindex, qsa
from b12x.attention.isoindex._gauges import IsoIndexGauge

from hyperflare_recipes.components.linear import (
    _parallel_mx_projections,
    _parallel_mx_projections_flags,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from ignition.preparation.tuning import register_finalizer

_CONTEXTS = weakref.WeakValueDictionary()
_HANDLES = itertools.count()
_MUTABLE_BINDING_FIELDS = (
    "compressed_k_cache", "raw_k_ring", "raw_logical_positions",
    "raw_rope_positions", "raw_interval_start_positions", "output", "selected_positions",
)
_ISOINDEX_MUTABLE_BINDING_FIELDS = (
    "isoindex_msb", "isoindex_lsb", "isoindex_scale",
    "raw_k_ring", "raw_logical_positions",
    "raw_rope_positions", "raw_interval_start_positions", "output", "selected_positions",
)
_DYNAMIC_FIELDS = ("query", "index_query", "raw_index_key", "request_ids", "query_positions",
                   "rope_positions", "sequence_lengths", "query_start_loc", "num_accepted_tokens", "is_prefilling")
_ISOINDEX_SENTINEL_DYNAMIC_FIELDS = (
    "iso_request_ids", "iso_query_positions", "iso_sequence_lengths", "iso_raw_state_slot_ids",
)


def _unpack_isoindex_binding_kwargs(flat: dict, lsb_bits: int) -> dict:
    """Reassemble validated IsoIndexGauge and IsoIndexTables from explicit tensor operands."""
    out = dict(flat)
    gauge = IsoIndexGauge.from_validated(
        mu_k_nope=out.pop("gauge_mu_k_nope"),
        gq_rope=out.pop("gauge_gq_rope"),
        gk_rope=out.pop("gauge_gk_rope"),
        GQ_nope=out.pop("gauge_GQ_nope"),
        GK_nope=out.pop("gauge_GK_nope"),
        rad128=out.pop("gauge_rad128"),
    )
    tables = b12x_isoindex.IsoIndexTables(
        lsb_bits=lsb_bits,
        lut=out.pop("tables_lut"),
        sub_thresh=out.pop("tables_sub_thresh"),
        dummy_f32=out.pop("tables_dummy_f32"),
        dummy_i64=out.pop("tables_dummy_i64"),
    )
    out["gauge"] = gauge
    out["tables"] = tables
    return out


@torch.library.custom_op("flare::parallel_qsa", mutates_args=("writes", "workspace"))
def _parallel_qsa(source: torch.Tensor, reads: list[torch.Tensor], writes: list[torch.Tensor],
                  workspace: torch.Tensor, handle: int) -> None:
    _CONTEXTS[handle].run(reads, writes, workspace)


@_parallel_qsa.register_fake
def _fake_parallel_qsa(source, reads, writes, workspace, handle):
    pass


class FunctionalQSA:
    def __init__(self, attention):
        self.plan = attention.plan
        self.is_isoindex = getattr(attention, "isoindex_enabled", False)
        self.isoindex_lsb_bits = getattr(attention, "isoindex_lsb_bits", None)
        self.mutable_fields = (
            _ISOINDEX_MUTABLE_BINDING_FIELDS if self.is_isoindex else _MUTABLE_BINDING_FIELDS
        )
        self.read_names = tuple(
            name for name in attention.binding_kwargs if name not in self.mutable_fields
        )
        dynamic_example = attention.dynamic()
        if self.is_isoindex and "iso_request_ids" in dynamic_example:
            self.dynamic_fields = (*_DYNAMIC_FIELDS, *_ISOINDEX_SENTINEL_DYNAMIC_FIELDS)
        else:
            self.dynamic_fields = _DYNAMIC_FIELDS
        self.cache_only = attention.cache_only
        self.selection_only = attention.sparse is not None
        self.handle = next(_HANDLES)
        _CONTEXTS[self.handle] = self

    def __call__(self, source, bindings, dynamic, workspace):
        reads = [bindings[name] for name in self.read_names] + [dynamic[name] for name in self.dynamic_fields]
        writes = [bindings[name] for name in self.mutable_fields]
        _parallel_qsa(source, reads, writes, workspace, self.handle)

    def run(self, reads, writes, workspace):
        count = len(self.read_names)
        bindings = dict(zip(self.read_names, reads[:count], strict=True))
        bindings.update(zip(self.mutable_fields, writes, strict=True))
        dynamic = dict(zip(self.dynamic_fields, reads[count:], strict=True))
        if self.is_isoindex:
            binding = b12x_isoindex.bind(
                self.plan,
                scratch=workspace,
                **_unpack_isoindex_binding_kwargs(bindings, self.isoindex_lsb_bits),
            )
            b12x_isoindex.run(
                binding, **dynamic, selection_only=self.selection_only, cache_only=self.cache_only
            )
            return
        binding = qsa.bind(self.plan, scratch=workspace, **bindings)
        qsa.run(binding, **dynamic,
                selection_only=self.selection_only, cache_only=self.cache_only)


class ConcurrentAttention:
    """Prepared events and disjoint scratch for QKV, index projection, and QSA/IsoIndex.

    The opaque QSA/IsoIndex call reconstructs its binding from explicit tensor
    operands so compiler functionalization cannot detach mutations from their
    storage. Its source operand keeps projection input live through the
    selector join. b12x owns selection, attention, and the selection-stream
    join. The context registry retains only weak references; the prepared
    attention owns its context until all captured graphs have drained.
    """

    def __init__(self, attention, *, session, workspace):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        self.attention, self.arena = attention, workspace
        self.is_isoindex = getattr(attention, "isoindex_enabled", False)
        self.isoindex_lsb_bits = getattr(attention, "isoindex_lsb_bits", None)
        self.mutable_fields = (
            _ISOINDEX_MUTABLE_BINDING_FIELDS if self.is_isoindex else _MUTABLE_BINDING_FIELDS
        )
        self.projections = tuple(attention.projections[key]
                                 for key in ("qkv_proj", "indexer.index_qk_proj"))
        self.values, self.scales, self.outputs, self.plans = [], [], [], []
        for projection in self.projections:
            values, scales, gain, fp4 = _weight_parts(projection.weight)
            if (values.dtype not in (torch.float8_e4m3fn, torch.uint8) or gain is not None or fp4
                    or projection.bias is not None):
                raise ValueError("concurrent attention projections require unbiased MXFP8 or MXFP4 weights")
            self.values.append(values)
            self.scales.append(scales.view(torch.uint8))
            self.outputs.append(projection.output)
            self.plans.append(projection.plan.handle)
        workspace.register_parallel(attention.plan, *(projection.plan for projection in self.projections))
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.ready, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.ready.record(self.stream)
        self.done.record(self.stream)
        self.read_names = tuple(
            name for name in attention.binding_kwargs if name not in self.mutable_fields
        )
        self.dynamic_names = tuple(attention.dynamic())
        self.handle = next(_HANDLES)
        _CONTEXTS[self.handle] = self
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        register_finalizer(session, self.refresh, workspace=workspace)

    def refresh(self):
        self.workspace, *self.projection_workspaces = self.arena.views(*(
            ((plan.memory_requirements().scratch_nbytes,), torch.uint8)
            for plan in (self.attention.plan, *(projection.plan for projection in self.projections))))
        self.flag_tensors, self.flag_indices = pack_persistent_flags(
            [ensure_persistent_flags(projection) for projection in self.projections]
        )

    def functional(self, *, session):
        self.output_layouts = tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in self.outputs)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.workspace_bytes = self.workspace.numel()
        self.projection_workspace_bytes = tuple(t.numel() for t in self.projection_workspaces)
        self.outputs = self.workspace = self.projection_workspaces = None
        self.arena = None

    def project_runtime(self, source):
        outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                   for shape, stride, dtype in self.output_layouts]
        workspaces = [torch.empty(size, dtype=torch.uint8, device=source.device)
                      for size in self.projection_workspace_bytes]
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _parallel_mx_projections_flags(source, self.values, self.scales, outputs,
                workspaces, flag_tensors, self.flag_indices, self.plans, self.stream_handle, False)
        else:
            _parallel_mx_projections(source, self.values, self.scales, outputs,
                workspaces, self.plans, self.stream_handle, False)
        return outputs, workspaces

    def attend_runtime(self, source, bindings, dynamic, projection_workspaces):
        reads = ([bindings[name] for name in self.read_names]
                 + [dynamic[name] for name in self.dynamic_names] + projection_workspaces)
        writes = [bindings[name] for name in self.mutable_fields]
        workspace = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=source.device)
        _parallel_qsa(source, reads, writes, workspace, self.handle)

    def project(self, source):
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _parallel_mx_projections_flags(source, self.values, self.scales, self.outputs,
                self.projection_workspaces, flag_tensors, self.flag_indices, self.plans, self.stream_handle, False)
        else:
            _parallel_mx_projections(source, self.values, self.scales, self.outputs,
                self.projection_workspaces, self.plans, self.stream_handle, False)

    def attend(self, source):
        bindings = self.attention.binding_kwargs
        dynamic = self.attention.dynamic()
        reads = [bindings[name] for name in self.read_names] + [dynamic[name] for name in self.dynamic_names]
        writes = [bindings[name] for name in self.mutable_fields]
        _parallel_qsa(source, reads, writes, self.workspace, self.handle)
        return self.attention.scratch.attended

    def run(self, reads, writes, workspace):
        count = len(self.read_names)
        bindings = dict(zip(self.read_names, reads[:count], strict=True))
        bindings.update(zip(self.mutable_fields, writes, strict=True))
        dynamic = reads[count:count + len(self.dynamic_names)]
        dynamic_map = dict(zip(self.dynamic_names, dynamic, strict=True))
        # Compiled metadata can be materialized after the projection-stream fork.
        self.stream.wait_stream(torch.cuda.current_stream(workspace.device))
        self.ready.record(self.stream)
        if self.is_isoindex:
            binding = b12x_isoindex.bind(
                self.attention.plan,
                scratch=workspace,
                **_unpack_isoindex_binding_kwargs(bindings, self.isoindex_lsb_bits),
                selection_stream=self.stream,
                selection_done=self.done,
            )
            b12x_isoindex.run(binding, **dynamic_map, index_ready=self.ready)
            return
        binding = qsa.bind(self.attention.plan, scratch=workspace, **bindings,
                           selection_stream=self.stream, selection_done=self.done)
        qsa.run(binding, **dynamic_map, index_ready=self.ready)
