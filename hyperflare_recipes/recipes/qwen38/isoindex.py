# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B IsoIndex parameters, paged bit-plane state, and validated gauge sidecars."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import importlib.util
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    param,
)
from ignition.preparation.rebuild_manifest import weight_container

from .geometry import QWEN4_35B_GEOMETRY, QwenGeometry

if TYPE_CHECKING:
    import torch
    from b12x.attention import isoindex as b12x_isoindex
    from b12x.attention.isoindex._gauges import IsoIndexGauge

ISOINDEX_PAGE_TOKENS = 128
ISOINDEX_MODES = ("2+4b", "2+2b")
ISOINDEX_PRECISIONS = ("int6", "int4")
_PRECISION_TO_MODE = {"int6": "2+4b", "int4": "2+2b"}
# Ten QSA layers x (~33.25 KiB gauge tensors) + ~1 KiB shared lookup tables.
_ESTIMATED_GAUGE_WEIGHT_BYTES = 10 * 34_048 + 1024
ISOINDEX_GAUGE_KEYS = (
    "gauge_mu_k_nope",
    "gauge_gq_rope",
    "gauge_gk_rope",
    "gauge_GQ_nope",
    "gauge_GK_nope",
    "gauge_rad128",
)
ISOINDEX_TABLE_KEYS = (
    "tables_lut",
    "tables_sub_thresh",
)
ISOINDEX_SIDECAR_KEYS = (*ISOINDEX_GAUGE_KEYS, *ISOINDEX_TABLE_KEYS)


class QSAPageFieldSpec(NamedTuple):
    """Per-page tensor metadata shared across allocation, resizing, checkpoints, and export."""

    attr: str
    storage_name: str
    boundary_suffix: str
    pin_in_device: bool
    tokens_per_record: int


def resize_qsa_pages(
    state,
    pages: int,
    *,
    metadata_mode=None,
    storage=None,
    prefix: str = "",
    backed_pages: int | None = None,
):
    """Reallocate paged QSA/IsoIndex cache pools while preserving raw selector slots."""
    if type(pages) is not int or pages <= 0:
        raise ValueError("QSA page capacity must be positive")
    import torch

    def pages_like(value: torch.Tensor, name: str, *, pin_in_device: bool) -> torch.Tensor:
        shape = (pages, *value.shape[1:])
        if metadata_mode is not None:
            from ignition.preparation.deferred import deferred_tensor

            return deferred_tensor(shape, dtype=value.dtype, device=value.device, mode=metadata_mode)
        if storage is not None:
            options = {"pin_in_device": True} if pin_in_device else {}
            return storage.device_allocate(
                prefix + name,
                shape,
                value.dtype,
                group="KV_PAGES",
                maximum=pages,
                units=backed_pages,
                **options,
            )
        return torch.zeros(shape, dtype=value.dtype, device=value.device)

    updates = {
        spec.attr: pages_like(
            getattr(state, spec.attr), spec.storage_name, pin_in_device=spec.pin_in_device
        )
        for spec in state.PAGE_FIELD_SPECS
    }
    return replace(state, **updates)


def b12x_isoindex_module():
    """Import and return ``b12x.attention.isoindex`` lazily so non-IsoIndex paths stay decoupled."""
    from b12x.attention import isoindex as module

    return module


def b12x_isoindex_symbol(name: str):
    """Resolve an IsoIndex symbol from the public b12x module, falling back to ``_gauges``."""
    module = b12x_isoindex_module()
    value = getattr(module, name, None)
    if value is not None:
        return value
    from b12x.attention.isoindex import _gauges

    return getattr(_gauges, name)


def pack_isoindex_sidecar(gauge, tables) -> dict[str, torch.Tensor]:
    """Flatten persistent gauge and codec table containers into named tensor operands."""
    return {
        "gauge_mu_k_nope": gauge.mu_k_nope,
        "gauge_gq_rope": gauge.gq_rope,
        "gauge_gk_rope": gauge.gk_rope,
        "gauge_GQ_nope": gauge.GQ_nope,
        "gauge_GK_nope": gauge.GK_nope,
        "gauge_rad128": gauge.rad128,
        "tables_lut": tables.lut,
        "tables_sub_thresh": tables.sub_thresh,
    }


def unpack_isoindex_binding_kwargs(flat: Mapping[str, Any], lsb_bits: int) -> dict[str, Any]:
    """Reassemble validated IsoIndexGauge and IsoIndexTables from flat tensor operands."""
    module = b12x_isoindex_module()
    gauge_cls = b12x_isoindex_symbol("IsoIndexGauge")
    out = dict(flat)
    out["gauge"] = gauge_cls.from_validated(
        mu_k_nope=out.pop("gauge_mu_k_nope"),
        gq_rope=out.pop("gauge_gq_rope"),
        gk_rope=out.pop("gauge_gk_rope"),
        GQ_nope=out.pop("gauge_GQ_nope"),
        GK_nope=out.pop("gauge_GK_nope"),
        rad128=out.pop("gauge_rad128"),
    )
    out["tables"] = module.IsoIndexTables(
        lsb_bits=lsb_bits,
        lut=out.pop("tables_lut"),
        sub_thresh=out.pop("tables_sub_thresh"),
    )
    return out


def bind_qsa_plan(plan, *, scratch, kwargs: Mapping[str, Any], isoindex_lsb_bits: int | None = None, **extra):
    """Bind a QSA or IsoIndex execution plan from flat tensor operands."""
    if isoindex_lsb_bits is not None:
        module = b12x_isoindex_module()
        return module.bind(
            plan,
            scratch=scratch,
            **unpack_isoindex_binding_kwargs(kwargs, isoindex_lsb_bits),
            **extra,
        )
    from b12x.attention import qsa

    return qsa.bind(plan, scratch=scratch, **kwargs, **extra)


def isoindex_sentinels(
    valid: torch.Tensor,
    row_ids: torch.Tensor,
    positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded IsoIndex sentinel metadata tensors mapping inactive tokens to row ``rows``."""
    import torch

    iso_valid = valid & (row_ids >= 0) & (row_ids < rows)
    iso_req = torch.where(iso_valid, row_ids, rows)
    iso_pos = torch.where(iso_valid, positions, 0)
    iso_seq = torch.cat(
        (sequence_lengths, torch.zeros((1,), dtype=torch.int32, device=sequence_lengths.device))
    )
    iso_raw = torch.cat(
        (raw_state_slot_ids, torch.full((1,), -1, dtype=torch.int64, device=raw_state_slot_ids.device))
    )
    return iso_req, iso_pos, iso_seq, iso_raw


def mode_for_precision(precision: str) -> str:
    mode = _PRECISION_TO_MODE.get(precision)
    if mode is None:
        raise ValueError(
            f"unsupported IsoIndex precision {precision!r}; expected one of {ISOINDEX_PRECISIONS}"
        )
    return mode


def lsb_bits_for_mode(mode: str | None) -> int | None:
    if mode is None:
        return None
    if mode == "2+4b":
        return 4
    if mode == "2+2b":
        return 2
    raise ValueError(f"unsupported IsoIndex mode {mode!r}; expected one of {ISOINDEX_MODES}")


def isoindex_target_layer_page_bytes(*, world_size: int, lsb_bits: int) -> int:
    """Exact per-page bytes for one Qwen4-35B-A3B target QSA layer with IsoIndex (128 tok/page)."""
    if lsb_bits not in (2, 4):
        raise ValueError(f"unsupported IsoIndex lsb_bits {lsb_bits!r}; expected 2 or 4")
    local_kv_heads = max(1, QWEN4_35B_GEOMETRY.num_key_value_heads // world_size)
    main_kv_page_nbytes = 2 * ISOINDEX_PAGE_TOKENS * local_kv_heads * QWEN4_35B_GEOMETRY.head_dim
    groups_per_page = ISOINDEX_PAGE_TOKENS // 4
    lsb_bytes_per_group = 64 if lsb_bits == 4 else 32
    isoindex_page_nbytes = groups_per_page * (32 + lsb_bytes_per_group + 2)
    return main_kv_page_nbytes + isoindex_page_nbytes


def isoindex_total_page_bytes(
    *,
    world_size: int,
    lsb_bits: int,
    include_classic_mtp_draft: bool = False,
    geometry: QwenGeometry = QWEN4_35B_GEOMETRY,
) -> int:
    """Total per-rank bytes per 128-token KV page across all target QSA layers (plus optional MTP draft)."""
    target_bytes = len(geometry.qsa_layers) * isoindex_target_layer_page_bytes(
        world_size=world_size, lsb_bits=lsb_bits
    )
    if not include_classic_mtp_draft:
        return target_bytes
    local_kv_heads = max(1, geometry.num_key_value_heads // world_size)
    draft_main_kv_bytes = 2 * ISOINDEX_PAGE_TOKENS * local_kv_heads * geometry.head_dim
    draft_compressed_bytes = (ISOINDEX_PAGE_TOKENS // 4) * 128 * 2
    return target_bytes + draft_main_kv_bytes + draft_compressed_bytes


def isoindex_state_row_delta(
    *,
    world_size: int,
    lsb_bits: int,
    speculative_tokens: int,
    position_axes: int,
    include_classic_mtp_draft: bool = False,
    geometry: QwenGeometry = QWEN4_35B_GEOMETRY,
) -> int:
    """Exact continuation-row byte delta from 64-token QSA to 128-token IsoIndex.

    Every ``StateLayout`` region is 256-byte aligned and ``row_bytes`` is
    256-byte rounded, so comparing only the target QSA (and optional classic
    MTP draft QSA) region specs gives the exact row-size difference across
    plain, MTP, DFlash2, and Tether layouts.
    """
    from ignition.components.state import StateLayout

    from .state import _draft_qsa_state_specs, _target_qsa_state_specs

    base_specs = _target_qsa_state_specs(
        geometry,
        world_size=world_size,
        speculative_tokens=speculative_tokens,
        page_size=64,
        position_axes=3,
        isoindex_lsb_bits=None,
    )
    iso_specs = _target_qsa_state_specs(
        geometry,
        world_size=world_size,
        speculative_tokens=speculative_tokens,
        page_size=ISOINDEX_PAGE_TOKENS,
        position_axes=position_axes,
        isoindex_lsb_bits=lsb_bits,
    )
    if include_classic_mtp_draft and speculative_tokens > 0:
        base_specs.extend(
            _draft_qsa_state_specs(
                geometry,
                world_size=world_size,
                speculative_tokens=speculative_tokens,
                page_size=64,
            )
        )
        iso_specs.extend(
            _draft_qsa_state_specs(
                geometry,
                world_size=world_size,
                speculative_tokens=speculative_tokens,
                page_size=ISOINDEX_PAGE_TOKENS,
            )
        )
    return (
        StateLayout.from_specs(iso_specs).row_bytes
        - StateLayout.from_specs(base_specs).row_bytes
    )


@dataclass(frozen=True)
class IsoIndexParameters(ParameterGroup):
    """CLI parameters and planning adjustments for Qwen4-35B-A3B IsoIndex.

    IsoIndex replaces Qwen Sparse Attention (QSA) BF16 compressed-key scanning
    (64.0 B/tok/layer) across all ten target QSA layers on SM120/SM121 with
    nested 2-bit coarse MSB plus 4-bit (``int6`` / ``2+4b``, 24.5 B/tok/layer)
    or 2-bit (``int4`` / ``2+2b``, 16.5 B/tok/layer) residual LSB bit-planes on
    128-token KV pages, rotated into per-layer Mean-Centered Block
    Bures-Wasserstein dual gauges calibrated at export time.

    Pass 1 evaluates a rectified-Gaussian score mean ``mu_S`` and cross-head
    standard deviation ``sigma_S`` per 4-token key group and builds the
    two-sided screening interval ``[L, U] = clamp(mu_S +/- z * sigma_S, 0, 65504)``.
    Groups with ``L > tau_U`` enter top-K directly (Certain), groups with
    ``U < tau_L`` are pruned without reading LSB planes, and boundary groups
    (Survivors) are refined in Pass 2 using the LSB plane. Larger ``--isoindex-z``
    widens the interval, refining more survivors for higher recall at modest
    Pass-2 bandwidth cost.

    Standard operating points mapped to orthogonal CLI flags:

    ==========  =========  ========  =====  ==============  ========================================
    Profile     Precision  Layout    z      10-layer B/tok  CLI invocation
    ==========  =========  ========  =====  ==============  ========================================
    IsoBal      int6       2+4b      1.0    245.0           --isoindex
    IsoAcc      int6       2+4b      1.5    245.0           --isoindex --isoindex-z 1.5
    IsoFast     int4       2+2b      1.0    165.0           --isoindex --isoindex-precision int4
    ==========  =========  ========  =====  ==============  ========================================

    Pass-1 screening sensitivity to ``--isoindex-z`` (256K GovReport reference
    sweep, ``int6`` / ``2+4b``, budget 512 groups / 2,048 tokens):

    =====  =============  ==========  =============  =================
    z      Survivors (%)  Recall@512  Certain (%)    Certain Prec. (%)
    =====  =============  ==========  =============  =================
    0.50   1.14           92.91       50.88          93.29
    0.75   1.87           96.24       36.22          97.43
    1.00   2.78           97.41       26.21          99.31
    1.25   3.96           97.75       18.92          99.86
    1.50   5.48           97.83       13.73          99.99
    2.00   9.91           97.84        7.19         100.00
    =====  =============  ==========  =============  =================
    """

    enabled: bool = param(
        False,
        flag="--isoindex",
        group="advanced options",
        scope=ParameterScope.TARGET_WEIGHT,
        help="enable IsoIndex CuTeDSL bit-plane sparse indexer for Qwen4-35B-A3B target QSA "
             "layers (defaults to IsoBal: int6 / 2+4b, 24.5 B/tok/layer, z=1.0); "
             "auto-calibrates and caches per-layer dual gauges (.safetensors) during export from "
             "the bundled multi-domain dataset (or --isoindex-calibration-dataset PATH); sets KV "
             "page size to 128 tokens; requires SM120/SM121 GPUs",
    )
    precision: str = param(
        "int6",
        flag="--isoindex-precision",
        choices=ISOINDEX_PRECISIONS,
        group="advanced options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="int6",
        help="IsoIndex compressed-key bit-plane precision: int6 (2+4b, 64 levels, 24.5 B/tok/layer; "
             "IsoBal/IsoAcc) or int4 (2+2b, 16 levels, 16.5 B/tok/layer; IsoFast); "
             "requires --isoindex",
    )
    calibration_dataset: str | None = param(
        None,
        flag="--isoindex-calibration-dataset",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.NONE,
        help="override the bundled multi-domain calibration dataset with a custom .jsonl or "
             ".jsonl.gz file (each line containing a 'text' field and optional 'domain' field) "
             "for export-time IsoIndex dual-gauge calibration; hashed into the gauge cache key; "
             "requires --isoindex",
    )
    z_param: float = param(
        1.0,
        flag="--isoindex-z",
        metavar="Z",
        value_type=float,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="1.0",
        help="Pass-1 Bachelier-Stein screening half-width z (> 0) in [mu +/- z*sigma]: larger z "
             "sends more boundary candidates to Pass-2 refinement for higher recall (1.0 = "
             "IsoBal/IsoFast, 1.5 = IsoAcc); requires --isoindex",
    )

    @property
    def mode(self) -> str | None:
        if not self.enabled:
            return None
        return mode_for_precision(self.precision)

    @property
    def lsb_bits(self) -> int | None:
        return lsb_bits_for_mode(self.mode)

    def status_parts(self, context: ParameterContext) -> list[str]:
        del context
        if not self.enabled:
            return []
        return [f"IsoIndex {self.precision} ({self.mode})"]

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled:
            if "--isoindex-precision" in context.explicit_flags or self.precision != "int6":
                raise UsageError("--isoindex-precision requires --isoindex")
            if (
                "--isoindex-calibration-dataset" in context.explicit_flags
                or self.calibration_dataset is not None
            ):
                raise UsageError("--isoindex-calibration-dataset requires --isoindex")
            if (
                "--isoindex-z" in context.explicit_flags
                or isinstance(self.z_param, bool)
                or not isinstance(self.z_param, (int, float))
                or not math.isfinite(float(self.z_param))
                or float(self.z_param) != 1.0
            ):
                raise UsageError("--isoindex-z requires --isoindex")
            return

        if self.precision not in ISOINDEX_PRECISIONS:
            raise UsageError(
                f"--isoindex-precision must be one of {ISOINDEX_PRECISIONS}, got {self.precision!r}"
            )
        if (
            not isinstance(self.z_param, (int, float))
            or isinstance(self.z_param, bool)
            or not math.isfinite(float(self.z_param))
            or float(self.z_param) <= 0.0
        ):
            raise UsageError("--isoindex-z must be a finite positive float")
        if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
            raise UsageError("--isoindex requires SM120/SM121 GPUs")
        try:
            has_b12x_isoindex = importlib.util.find_spec("b12x.attention.isoindex") is not None
        except ModuleNotFoundError:
            has_b12x_isoindex = False
        if not has_b12x_isoindex:
            raise UsageError(
                "--isoindex requires FlashInfer/b12x with b12x.attention.isoindex support"
            )

        if self.calibration_dataset is not None:
            dataset_path = Path(self.calibration_dataset).expanduser()
            if not dataset_path.is_file():
                raise UsageError(
                    f"--isoindex-calibration-dataset file does not exist: {dataset_path}"
                )
        else:
            from .isoindex_calibration import calibration_corpus_path

            corpus_path = calibration_corpus_path()
            if not corpus_path.is_file():
                raise UsageError(
                    f"bundled IsoIndex calibration dataset is missing at {corpus_path}; "
                    "pass --isoindex-calibration-dataset PATH to supply one"
                )

        if (
            context.checkpoint is not None
            and context.checkpoint.context is not None
            and context.checkpoint.context % ISOINDEX_PAGE_TOKENS
        ):
            raise UsageError(
                f"--isoindex requires checkpoint context divisible by {ISOINDEX_PAGE_TOKENS}"
            )
        if context.root is not None:
            if context.root.prefill_chunk % ISOINDEX_PAGE_TOKENS:
                raise UsageError(
                    f"--isoindex requires --prefill-chunk-size divisible by {ISOINDEX_PAGE_TOKENS}"
                )

    def adjust_page_tokens(self, page_tokens: int, context: ParameterContext) -> int:
        del context
        return ISOINDEX_PAGE_TOKENS if self.enabled else page_tokens

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        del context
        if not self.enabled:
            return weights_bytes
        return weights_bytes + _ESTIMATED_GAUGE_WEIGHT_BYTES

    def adjust_rank_costs(self, costs, context: ParameterContext):
        if not self.enabled:
            return costs
        assert self.lsb_bits is not None
        world_size = context.world_size or 1
        root = context.root
        spec = None if root is None else root.speculation
        has_spec = spec is not None
        spec_method = (spec.method or "mtp") if has_spec else None
        has_classic_mtp = spec_method == "mtp"
        speculative_tokens = 7 if has_spec else 0
        vision = None if root is None else root.vision
        lmo = root is not None and (
            vision is None or vision.effective_image_concurrency(root.max_concurrency) == 0
        )
        position_axes = 1 if lmo else 3

        state_row_delta = isoindex_state_row_delta(
            world_size=world_size,
            lsb_bits=self.lsb_bits,
            speculative_tokens=speculative_tokens,
            position_axes=position_axes,
            include_classic_mtp_draft=has_classic_mtp,
            geometry=QWEN4_35B_GEOMETRY,
        )
        page_bytes = isoindex_total_page_bytes(
            world_size=world_size,
            lsb_bits=self.lsb_bits,
            include_classic_mtp_draft=has_classic_mtp,
            geometry=QWEN4_35B_GEOMETRY,
        )
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + state_row_delta,
            page_bytes=page_bytes,
        )

    def manifest_parameters(self, context: ParameterContext):
        if not self.enabled:
            return []
        from .isoindex_calibration import (
            CALIBRATION_VERSION,
            DEFAULT_MAX_DOC_TOKENS,
            calibration_corpus_path,
            calibration_corpus_sha256,
            effective_calibration_max_doc_tokens,
        )

        corpus = (
            calibration_corpus_path()
            if self.calibration_dataset is None
            else Path(self.calibration_dataset).expanduser()
        )
        try:
            corpus_sha = calibration_corpus_sha256(corpus)
        except OSError as exc:
            raise UsageError(
                f"failed to read IsoIndex calibration dataset {corpus}: {exc}"
            ) from exc
        context_tokens = (
            None
            if context.checkpoint is None or context.checkpoint.context is None
            else int(context.checkpoint.context)
        )
        cal_max = effective_calibration_max_doc_tokens(context_tokens)
        suffix = "" if cal_max == DEFAULT_MAX_DOC_TOKENS else f":max{cal_max}"
        digest = f"calibrated:v{CALIBRATION_VERSION}:{corpus_sha}{suffix}"
        return [
            ("qwen4.isoindex_mode", ParameterScope.TARGET_WEIGHT, self.mode),
            ("qwen4.isoindex_z", ParameterScope.DEPLOYMENT, float(self.z_param)),
            ("qwen4.isoindex_gauges_sha256", ParameterScope.TARGET_WEIGHT, digest),
        ]

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        return super().reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        del context
        if not self.enabled:
            return {}
        return {
            "isoindex": {
                "enabled": True,
                "precision": self.precision,
                "mode": self.mode,
                "calibration_dataset": self.calibration_dataset,
                "z_param": float(self.z_param),
            }
        }


@weight_container(("mu_k_nope", "gq_rope", "gk_rope", "GQ_nope", "GK_nope", "rad128"))
@dataclass(frozen=True)
class LayerIsoIndexGauge:
    """Relocatable persistent per-layer IsoIndex dual gauge tensors."""

    mu_k_nope: torch.Tensor
    gq_rope: torch.Tensor
    gk_rope: torch.Tensor
    GQ_nope: torch.Tensor
    GK_nope: torch.Tensor
    rad128: torch.Tensor

    def as_b12x_gauge(self) -> IsoIndexGauge:
        gauge_cls = b12x_isoindex_symbol("IsoIndexGauge")

        return gauge_cls.from_validated(
            mu_k_nope=self.mu_k_nope,
            gq_rope=self.gq_rope,
            gk_rope=self.gk_rope,
            GQ_nope=self.GQ_nope,
            GK_nope=self.GK_nope,
            rad128=self.rad128,
        )


@weight_container(("lut", "sub_thresh"))
@dataclass(frozen=True)
class IsoIndexRuntimeTables:
    """Relocatable persistent IsoIndex codec tables shared across target QSA layers."""

    lsb_bits: int
    lut: torch.Tensor
    sub_thresh: torch.Tensor

    def as_b12x_tables(self) -> b12x_isoindex.IsoIndexTables:
        module = b12x_isoindex_module()

        return module.IsoIndexTables(
            lsb_bits=self.lsb_bits,
            lut=self.lut,
            sub_thresh=self.sub_thresh,
        )


@weight_container(("layers", "tables"))
@dataclass(frozen=True)
class IsoIndexSidecar:
    """Validated per-layer gauges and codec tables declared in the model weight manifest."""

    layers: Mapping[int, LayerIsoIndexGauge]
    tables: IsoIndexRuntimeTables
    lsb_bits: int
    z_param: float
    sha256: str

    @property
    def allocated_bytes(self) -> int:
        total = self.tables.lut.nbytes + self.tables.sub_thresh.nbytes
        for layer in self.layers.values():
            total += sum(
                getattr(layer, name).nbytes
                for name in ("mu_k_nope", "gq_rope", "gk_rope", "GQ_nope", "GK_nope", "rad128")
            )
        return total

    @classmethod
    def load(
        cls,
        *,
        lsb_bits: int,
        z_param: float,
        device: torch.device | str,
        qsa_layers: Iterable[int],
        gauges_path: str | Path,
    ) -> IsoIndexSidecar:
        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        module = b12x_isoindex_module()
        load_gauges = b12x_isoindex_symbol("load_gauges")
        gauge_file_sha256 = b12x_isoindex_symbol("gauge_file_sha256")

        target_layers = tuple(int(layer) for layer in qsa_layers)
        dev = torch.device(device)
        resolved = Path(gauges_path).expanduser()
        loaded = load_gauges(resolved, expected_layers=target_layers, device="cpu")
        digest = gauge_file_sha256(resolved)

        def persist(tensor: torch.Tensor) -> torch.Tensor:
            cpu_tensor = tensor.contiguous()
            if dev.type == "cuda":
                persisted = persistent_empty(cpu_tensor.shape, cpu_tensor.dtype, dev).copy_(
                    cpu_tensor
                )
                record_numeric_tensor(persisted)
                return persisted
            return cpu_tensor.to(device=dev, dtype=cpu_tensor.dtype).contiguous()

        layer_entries = {
            layer: LayerIsoIndexGauge(
                mu_k_nope=persist(g.mu_k_nope),
                gq_rope=persist(g.gq_rope),
                gk_rope=persist(g.gk_rope),
                GQ_nope=persist(g.GQ_nope),
                GK_nope=persist(g.GK_nope),
                rad128=persist(g.rad128),
            )
            for layer, g in loaded.items()
        }
        raw_tables = module.allocate_tables(int(lsb_bits), "cpu")
        tables = IsoIndexRuntimeTables(
            lsb_bits=int(lsb_bits),
            lut=persist(raw_tables.lut),
            sub_thresh=persist(raw_tables.sub_thresh),
        )
        return cls(
            layers=MappingProxyType(layer_entries),
            tables=tables,
            lsb_bits=int(lsb_bits),
            z_param=float(z_param),
            sha256=digest,
        )


@dataclass(frozen=True)
class IsoIndexQSAState:
    """Paged KV and IsoIndex 3-plane bit-plane state (msb/lsb/scale) without BF16 selector cache."""

    main_k_cache: torch.Tensor
    main_v_cache: torch.Tensor
    isoindex_msb: torch.Tensor
    isoindex_lsb: torch.Tensor
    isoindex_scale: torch.Tensor
    raw_k_ring: torch.Tensor
    raw_logical_positions: torch.Tensor
    raw_rope_positions: torch.Tensor
    raw_interval_start_positions: torch.Tensor
    lsb_bits: int = 4

    PAGE_FIELD_SPECS: ClassVar[tuple[QSAPageFieldSpec, ...]] = (
        QSAPageFieldSpec("main_k_cache", "key", "boundary_key", False, 1),
        QSAPageFieldSpec("main_v_cache", "value", "boundary_value", False, 1),
        QSAPageFieldSpec("isoindex_msb", "iso_msb", "boundary_msb", True, 4),
        QSAPageFieldSpec("isoindex_lsb", "iso_lsb", "boundary_lsb", True, 4),
        QSAPageFieldSpec("isoindex_scale", "iso_scale", "boundary_scale", True, 4),
    )
    PAGE_FIELDS: ClassVar[tuple[str, ...]] = tuple(spec.attr for spec in PAGE_FIELD_SPECS)

    @property
    def selector_cache_anchor(self) -> torch.Tensor:
        return self.isoindex_msb

    @classmethod
    def allocate(
        cls,
        *,
        pages: int,
        slots: int,
        device: torch.device | str,
        lsb_bits: int = 4,
        page_size: int = ISOINDEX_PAGE_TOKENS,
        position_axes: int = 1,
        draft_tokens: int = 0,
        kv_heads: int = 2,
    ) -> IsoIndexQSAState:
        if pages <= 0 or slots <= 0:
            raise ValueError("IsoIndex page and state capacities must be positive")
        import torch

        req = b12x_isoindex_module().cache_requirements(
            main_page_size=page_size,
            kv_heads=kv_heads,
            lsb_bits=lsb_bits,
            position_axes=position_axes,
            max_speculative_tokens=draft_tokens,
            kv_dtype=torch.float8_e4m3fn,
        )

        def zeros(shape, dtype):
            return torch.zeros(shape, device=device, dtype=dtype)

        def invalid(shape):
            return torch.full(shape, -1, device=device, dtype=torch.int64)

        return cls(
            main_k_cache=zeros((pages, *req.main_k_page_shape), req.kv_dtype),
            main_v_cache=zeros((pages, *req.main_v_page_shape), req.kv_dtype),
            isoindex_msb=zeros((pages, *req.isoindex_msb_page_shape), torch.uint8),
            isoindex_lsb=zeros((pages, *req.isoindex_lsb_page_shape), torch.uint8),
            isoindex_scale=zeros((pages, *req.isoindex_scale_page_shape), torch.float16),
            raw_k_ring=zeros((slots, *req.raw_k_ring_shape), torch.bfloat16),
            raw_logical_positions=invalid((slots, *req.raw_logical_positions_shape)),
            raw_rope_positions=invalid((slots, *req.raw_rope_positions_shape)),
            raw_interval_start_positions=invalid((slots,)),
            lsb_bits=int(lsb_bits),
        )

    def resize_pages_for_preparation(
        self,
        pages: int,
        *,
        metadata_mode=None,
        storage=None,
        prefix: str = "",
        backed_pages: int | None = None,
    ) -> IsoIndexQSAState:
        return resize_qsa_pages(
            self,
            pages,
            metadata_mode=metadata_mode,
            storage=storage,
            prefix=prefix,
            backed_pages=backed_pages,
        )


__all__ = [
    "ISOINDEX_GAUGE_KEYS",
    "QSAPageFieldSpec",
    "resize_qsa_pages",
    "ISOINDEX_MODES",
    "ISOINDEX_PAGE_TOKENS",
    "ISOINDEX_PRECISIONS",
    "ISOINDEX_SIDECAR_KEYS",
    "ISOINDEX_TABLE_KEYS",
    "IsoIndexParameters",
    "IsoIndexQSAState",
    "IsoIndexRuntimeTables",
    "IsoIndexSidecar",
    "LayerIsoIndexGauge",
    "b12x_isoindex_module",
    "b12x_isoindex_symbol",
    "bind_qsa_plan",
    "isoindex_sentinels",
    "isoindex_state_row_delta",
    "isoindex_target_layer_page_bytes",
    "isoindex_total_page_bytes",
    "lsb_bits_for_mode",
    "mode_for_precision",
    "pack_isoindex_sidecar",
    "unpack_isoindex_binding_kwargs",
]
