# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep QSA and IsoIndex selector execution beside QKV production through forward compilation."""

import itertools
import weakref

import torch
from b12x.attention import qsa

from hyperflare_recipes.components.linear import (
    _parallel_mx_projections,
    _parallel_mx_projections_flags,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from ignition.preparation.tuning import register_finalizer

from .isoindex import b12x_isoindex_module, bind_qsa_plan

_CONTEXTS = weakref.WeakValueDictionary()
_HANDLES = itertools.count()
_RAW_AND_OUTPUT_MUTABLE_FIELDS = (
    "raw_k_ring", "raw_logical_positions",
    "raw_rope_positions", "raw_interval_start_positions", "output", "selected_positions",
)
_MUTABLE_BINDING_FIELDS = ("compressed_k_cache", *_RAW_AND_OUTPUT_MUTABLE_FIELDS)
_ISOINDEX_CACHE_MUTABLE_FIELDS = (
    "isoindex_msb", "isoindex_lsb", "isoindex_scale",
    "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
)
_ISOINDEX_MUTABLE_BINDING_FIELDS = (
    *_ISOINDEX_CACHE_MUTABLE_FIELDS, "output", "selected_positions",
)


@torch.library.custom_op("flare::parallel_qsa", mutates_args=("writes", "workspace"))
def _parallel_qsa(source: torch.Tensor, reads: list[torch.Tensor], writes: list[torch.Tensor],
                  workspace: torch.Tensor, handle: int) -> None:
    _CONTEXTS[handle].run(reads, writes, workspace)


@_parallel_qsa.register_fake
def _fake_parallel_qsa(source, reads, writes, workspace, handle):
    pass


@torch.library.custom_op(
    "flare::isoindex_select_async",
    mutates_args=("writes", "aux_workspace", "selected_positions", "proj_outputs", "proj_workspaces"),
)
def _isoindex_select_async_op(
    source: torch.Tensor,
    projected_index_read: torch.Tensor | None,
    reads: list[torch.Tensor],
    writes: list[torch.Tensor],
    aux_workspace: torch.Tensor,
    selected_positions: torch.Tensor,
    proj_values: list[torch.Tensor],
    proj_scales: list[torch.Tensor],
    proj_outputs: list[torch.Tensor],
    proj_workspaces: list[torch.Tensor],
    proj_plans: list[int],
    handle: int,
    stream_handle: int,
) -> None:
    _CONTEXTS[handle].run_select_async(
        source, projected_index_read, reads, writes, aux_workspace, selected_positions,
        proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans, stream_handle,
    )


@_isoindex_select_async_op.register_fake
def _fake_isoindex_select_async(
    source, projected_index_read, reads, writes, aux_workspace, selected_positions,
    proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::isoindex_select_async_flags",
    mutates_args=(
        "writes", "aux_workspace", "selected_positions",
        "proj_outputs", "proj_workspaces", "proj_flags",
    ),
)
def _isoindex_select_async_flags_op(
    source: torch.Tensor,
    projected_index_read: torch.Tensor | None,
    reads: list[torch.Tensor],
    writes: list[torch.Tensor],
    aux_workspace: torch.Tensor,
    selected_positions: torch.Tensor,
    proj_values: list[torch.Tensor],
    proj_scales: list[torch.Tensor],
    proj_outputs: list[torch.Tensor],
    proj_workspaces: list[torch.Tensor],
    proj_flags: list[torch.Tensor],
    proj_flag_indices: list[int],
    proj_plans: list[int],
    handle: int,
    stream_handle: int,
) -> None:
    _CONTEXTS[handle].run_select_async(
        source, projected_index_read, reads, writes, aux_workspace, selected_positions,
        proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans, stream_handle,
        proj_flags=proj_flags, proj_flag_indices=proj_flag_indices,
    )


@_isoindex_select_async_flags_op.register_fake
def _fake_isoindex_select_async_flags(
    source, projected_index_read, reads, writes, aux_workspace, selected_positions,
    proj_values, proj_scales, proj_outputs, proj_workspaces, proj_flags, proj_flag_indices,
    proj_plans, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::isoindex_attend_joined",
    mutates_args=("output", "aux_workspace"),
)
def _isoindex_attend_joined_op(
    reads: list[torch.Tensor],
    keepalive: list[torch.Tensor],
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    aux_workspace: torch.Tensor,
    handle: int,
    stream_handle: int,
) -> None:
    del keepalive
    _CONTEXTS[handle].run_attend_joined(reads, output, selected_positions, aux_workspace, stream_handle)


@_isoindex_attend_joined_op.register_fake
def _fake_isoindex_attend_joined(
    reads, keepalive, output, selected_positions, aux_workspace, handle, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::isoindex_attend_joined_flags",
    mutates_args=("output", "aux_workspace", "proj_flags"),
)
def _isoindex_attend_joined_flags_op(
    reads: list[torch.Tensor],
    keepalive: list[torch.Tensor],
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    aux_workspace: torch.Tensor,
    proj_flags: list[torch.Tensor],
    handle: int,
    stream_handle: int,
) -> None:
    del keepalive, proj_flags
    _CONTEXTS[handle].run_attend_joined(reads, output, selected_positions, aux_workspace, stream_handle)


@_isoindex_attend_joined_flags_op.register_fake
def _fake_isoindex_attend_joined_flags(
    reads, keepalive, output, selected_positions, aux_workspace, proj_flags, handle, stream_handle,
):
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
        self.dynamic_fields = tuple(attention.dynamic())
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
        binding = bind_qsa_plan(
            self.plan,
            scratch=workspace,
            kwargs=bindings,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        runner = b12x_isoindex_module() if self.is_isoindex else qsa
        runner.run(
            binding, **dynamic, selection_only=self.selection_only, cache_only=self.cache_only
        )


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
        binding = bind_qsa_plan(
            self.attention.plan,
            scratch=workspace,
            kwargs=bindings,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
            selection_stream=self.stream,
            selection_done=self.done,
        )
        runner = b12x_isoindex_module() if self.is_isoindex else qsa
        runner.run(binding, **dynamic_map, index_ready=self.ready)


class AsyncIsoIndexAttention:
    """Overlap unsharded IsoIndex Stage-1 selection with QKV projection and KV write.

    Synchronizes the auxiliary stream once after all IsoIndex metadata and inputs
    exist on the main stream, launches Stage-1 selection (and optionally
    ``indexer.index_qk_proj`` via ``ParallelProjections``) on the auxiliary stream,
    runs ``qkv_proj`` and QK-norm/MRoPE/KV-write concurrently on the main stream,
    and joins before Stage-2 sparse GQA.
    """

    def __init__(self, attention, *, workspace, parallel_projections=None):
        self.plan = attention.plan
        self.tokens = attention.tokens
        self.q_heads = attention.q_heads
        self.is_isoindex = True
        self.isoindex_lsb_bits = attention.isoindex_lsb_bits
        self.isoindex_position_axes = attention.isoindex_position_axes
        self.read_names = tuple(
            name for name in attention.binding_kwargs
            if name not in _ISOINDEX_MUTABLE_BINDING_FIELDS
        )
        self.dynamic_names = tuple(attention.dynamic())
        # Dynamic fields excluding query/index_query/raw_index_key (supplied separately at runtime).
        self.meta_dynamic_names = tuple(
            name for name in self.dynamic_names
            if name not in ("query", "index_query", "raw_index_key")
        )
        if parallel_projections is not None:
            workspace.register_parallel(
                attention.plan,
                attention.projections["qkv_proj"].plan,
                attention.projections["indexer.index_qk_proj"].plan,
            )
        else:
            workspace.register_parallel(
                attention.plan,
                attention.projections["qkv_proj"].plan,
            )
        self.stream_handle = workspace.auxiliary_stream.cuda_stream
        self.handle = next(_HANDLES)
        _CONTEXTS[self.handle] = self

    def functional(self, *, session):
        del session
        return self

    def run_select_async(
        self,
        source,
        projected_index_read,
        reads,
        writes,
        aux_workspace,
        selected_positions,
        proj_values,
        proj_scales,
        proj_outputs,
        proj_workspaces,
        proj_plans,
        stream_handle,
        *,
        proj_flags=(),
        proj_flag_indices=None,
    ):
        from hyperflare_recipes.components import sm103_projection

        main = torch.cuda.current_stream(aux_workspace.device)
        auxiliary = torch.cuda.ExternalStream(stream_handle, device=aux_workspace.device)
        # Synchronize the fork after all metadata and inputs are materialized on main.
        auxiliary.wait_stream(main)

        n_read = len(self.read_names)
        bindings = dict(zip(self.read_names, reads[:n_read], strict=True))
        bindings.update(zip(_ISOINDEX_CACHE_MUTABLE_FIELDS, writes, strict=True))
        attended = reads[n_read]
        dummy_query = reads[n_read + 1]
        meta_dynamic = dict(zip(self.meta_dynamic_names, reads[n_read + 2:], strict=True))
        bindings["output"] = attended
        bindings["selected_positions"] = selected_positions

        projected_index = proj_outputs[1] if proj_plans else projected_index_read
        dynamic = {
            "query": dummy_query,
            "index_query": projected_index[:, :512].view(self.tokens, 4, 128),
            "raw_index_key": projected_index[:, 512:],
            **meta_dynamic,
        }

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
            binding = bind_qsa_plan(
                self.plan,
                scratch=aux_workspace,
                kwargs=bindings,
                isoindex_lsb_bits=self.isoindex_lsb_bits,
            )
            b12x_isoindex_module().run(binding, **dynamic, selection_only=True)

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

    def run_attend_joined(self, reads, output, selected_positions, aux_workspace, stream_handle):
        main = torch.cuda.current_stream(output.device)
        main.wait_stream(torch.cuda.ExternalStream(stream_handle, device=output.device))
        n_read = len(self.read_names)
        n_cache = len(_ISOINDEX_CACHE_MUTABLE_FIELDS)
        bindings = dict(zip(self.read_names, reads[:n_read], strict=True))
        bindings.update(
            zip(_ISOINDEX_CACHE_MUTABLE_FIELDS, reads[n_read:n_read + n_cache], strict=True)
        )
        query, request_ids, query_positions = reads[n_read + n_cache:]
        bindings["output"] = output
        bindings["selected_positions"] = selected_positions
        binding = bind_qsa_plan(
            self.plan,
            scratch=aux_workspace,
            kwargs=bindings,
            isoindex_lsb_bits=self.isoindex_lsb_bits,
        )
        b12x_isoindex_module().run_sharded_attention(
            binding, query=query, request_ids=request_ids, query_positions=query_positions,
        )

    def start_selection(
        self,
        source,
        projected_index,
        metadata,
        constants,
        workspace_bytes,
        *,
        parallel_projections=None,
    ):
        device = source.device
        attended = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=device)
        selected = torch.empty((self.tokens, 2051), dtype=torch.int32, device=device)
        dummy_query = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=device)
        aux_workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)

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
            if self.isoindex_position_axes == 1
            else metadata.rope_positions
        )
        meta_map = {
            "request_ids": metadata.request_ids,
            "query_positions": metadata.query_positions,
            "rope_positions": rope_positions,
            "sequence_lengths": metadata.sequence_lengths,
            "query_start_loc": metadata.query_start_loc,
            "num_accepted_tokens": metadata.num_accepted_tokens,
            "is_prefilling": metadata.is_prefilling,
            "iso_request_ids": metadata.iso_request_ids,
            "iso_query_positions": metadata.iso_query_positions,
            "iso_sequence_lengths": metadata.iso_sequence_lengths,
            "iso_raw_state_slot_ids": metadata.iso_raw_state_slot_ids,
        }
        meta_reads = [meta_map[name] for name in self.meta_dynamic_names]
        reads = [bindings[name] for name in self.read_names] + [attended, dummy_query, *meta_reads]
        writes = [bindings[name] for name in _ISOINDEX_CACHE_MUTABLE_FIELDS]

        if proj_flags:
            _isoindex_select_async_flags_op(
                source, projected_index_read, reads, writes, aux_workspace, selected,
                proj_values, proj_scales, proj_outputs, proj_workspaces,
                proj_flags, proj_flag_indices, proj_plans,
                self.handle, self.stream_handle,
            )
        else:
            _isoindex_select_async_op(
                source, projected_index_read, reads, writes, aux_workspace, selected,
                proj_values, proj_scales, proj_outputs, proj_workspaces, proj_plans,
                self.handle, self.stream_handle,
            )

        keepalive = [
            source,
            projected_index_live,
            dummy_query,
            *meta_reads,
            *proj_workspaces,
        ]
        binding_reads = [bindings[name] for name in self.read_names] + writes
        return projected_qkv, (attended, selected, aux_workspace, binding_reads, keepalive, proj_flags)

    def finish_selection(self, pending, query, metadata):
        attended, selected, aux_workspace, binding_reads, keepalive, proj_flags = pending
        attend_reads = binding_reads + [query, metadata.request_ids, metadata.query_positions]
        if proj_flags:
            _isoindex_attend_joined_flags_op(
                attend_reads, keepalive, attended, selected, aux_workspace, proj_flags,
                self.handle, self.stream_handle,
            )
        else:
            _isoindex_attend_joined_op(
                attend_reads, keepalive, attended, selected, aux_workspace,
                self.handle, self.stream_handle,
            )
        return attended, selected
