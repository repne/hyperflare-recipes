# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export-time streaming multi-domain IsoIndex dual-gauge calibration for Qwen4-35B-A3B.

Runs pure-Python corpus/cache resolution without importing ``torch`` so CLI planning and
recipe discovery stay lightweight. At preparation/export time, when ``--isoindex`` is
enabled, runs native QSA over the bundled permissive calibration mix (or a custom dataset
passed via ``--isoindex-calibration-dataset PATH``) on the already-loaded target weights,
blends per-domain float64 sufficient statistics with decoupled NoPE/RoPE weights, fits the
per-layer Mean-Centered Block Bures-Wasserstein dual gauges, and saves a validated
``isoindex_gauge_v1`` ``.safetensors`` artifact.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import gc
import gzip
from hashlib import file_digest, sha256
import json
import mmap
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import TYPE_CHECKING
import uuid
import warnings

if TYPE_CHECKING:
    import torch
    from b12x.attention.isoindex import IsoIndexGauge, IsoIndexMoments

BUNDLED_CALIBRATION_CORPUS = Path(__file__).with_name("assets") / "isoindex_calibration_mix.jsonl.gz"
BUNDLED_CALIBRATION_LICENSES = Path(__file__).with_name("assets") / "ISOINDEX_CALIBRATION_LICENSES.md"

DEFAULT_DOMAIN_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "prose": 0.35,
        "code": 0.30,
        "chat_tools": 0.15,
        "math": 0.10,
        "multilingual": 0.10,
    }
)
DEFAULT_ROPE_MODE = "pool"
DEFAULT_Q_MIN_POS = 2048
DEFAULT_Q_STRIDE = 16
DEFAULT_MAX_DOC_TOKENS = 16384
DEFAULT_REG_FRAC = 1e-4
DEFAULT_RADEMACHER_SEED = 2026
CALIBRATION_VERSION = 1

GROUP_SIZE = 4
CALIBRATION_PAGE_SIZE = 64
EOS_TOKEN_ID = 248044

_CORPUS_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def calibration_corpus_path() -> Path:
    """Return the bundled permissive multi-domain IsoIndex calibration corpus path."""
    return BUNDLED_CALIBRATION_CORPUS


def calibration_corpus_sha256(path: str | Path | None = None) -> str:
    """Return the SHA-256 hex digest of the calibration corpus file (cached by stat)."""
    resolved = calibration_corpus_path() if path is None else Path(path).expanduser()
    stat = resolved.stat()
    cache_key = (str(resolved.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _CORPUS_SHA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with resolved.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    _CORPUS_SHA_CACHE[cache_key] = digest
    return digest


def load_calibration_mix(path: str | Path | None = None) -> list[dict[str, object]]:
    """Load the bundled or custom IsoIndex calibration corpus (``.jsonl.gz`` or ``.jsonl``)."""
    resolved = calibration_corpus_path() if path is None else Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"IsoIndex calibration corpus does not exist: {resolved}")
    opener = (
        (lambda p: gzip.open(p, "rt", encoding="utf-8"))
        if resolved.suffix == ".gz"
        else (lambda p: p.open("r", encoding="utf-8"))
    )
    docs: list[dict[str, object]] = []
    with opener(resolved) as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"IsoIndex calibration corpus {resolved} line {lineno}: invalid JSON ({exc})"
                ) from exc
            if not isinstance(rec, dict):
                raise ValueError(
                    f"IsoIndex calibration corpus {resolved} line {lineno}: expected a JSON object"
                )
            if not isinstance(rec.get("text"), str):
                raise ValueError(
                    f"IsoIndex calibration corpus {resolved} line {lineno}: missing string 'text' field"
                )
            domain = rec.get("domain")
            if domain is not None and not isinstance(domain, str):
                raise ValueError(
                    f"IsoIndex calibration corpus {resolved} line {lineno}: 'domain' must be a string"
                )
            docs.append(rec)
    if not docs:
        raise ValueError(f"IsoIndex calibration corpus {resolved} is empty")
    return docs


def select_strided_query_indices(
    chunk_start: int,
    chunk_len: int,
    *,
    q_min_pos: int,
    q_stride: int,
) -> list[int]:
    """Return chunk-local row indices hitting the global ``q_stride`` grid at/after ``q_min_pos``."""
    if chunk_len <= 0 or q_stride <= 0:
        return []
    q_start = max(0, int(q_min_pos) - int(chunk_start))
    if q_start >= chunk_len:
        return []
    rem = (int(chunk_start) + q_start) % int(q_stride)
    if rem != 0:
        q_start += int(q_stride) - rem
    if q_start >= chunk_len:
        return []
    return list(range(q_start, int(chunk_len), int(q_stride)))


def effective_calibration_max_doc_tokens(
    context_tokens: int | None,
    *,
    max_doc_tokens: int = DEFAULT_MAX_DOC_TOKENS,
) -> int:
    """Return the 64-aligned calibration document truncation limit for ``context_tokens``."""
    limit = int(max_doc_tokens)
    if context_tokens is not None:
        limit = min(limit, int(context_tokens))
    return max(CALIBRATION_PAGE_SIZE, (limit // CALIBRATION_PAGE_SIZE) * CALIBRATION_PAGE_SIZE)


def calibration_cache_key(
    *,
    headers_sha256: str,
    config_sha256: str,
    corpus_sha256: str,
    tokenizer_sha256: str = "",
    domain_weights: Mapping[str, float] = DEFAULT_DOMAIN_WEIGHTS,
    rope_mode: str = DEFAULT_ROPE_MODE,
    q_min_pos: int = DEFAULT_Q_MIN_POS,
    q_stride: int = DEFAULT_Q_STRIDE,
    max_doc_tokens: int = DEFAULT_MAX_DOC_TOKENS,
    reg_frac: float = DEFAULT_REG_FRAC,
    seed: int = DEFAULT_RADEMACHER_SEED,
) -> str:
    """Compute a deterministic cache key for export-time calibrated IsoIndex gauges."""
    payload = {
        "format": "isoindex_gauge_v1",
        "calibration_version": CALIBRATION_VERSION,
        "headers_sha256": str(headers_sha256),
        "config_sha256": str(config_sha256),
        "tokenizer_sha256": str(tokenizer_sha256),
        "corpus_sha256": str(corpus_sha256),
        "domain_weights": {str(k): float(v) for k, v in sorted(domain_weights.items())},
        "rope_mode": str(rope_mode),
        "q_min_pos": int(q_min_pos),
        "q_stride": int(q_stride),
        "max_doc_tokens": int(max_doc_tokens),
        "reg_frac": float(reg_frac),
        "seed": int(seed),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def calibration_cache_path(
    *,
    kernel_cache: Path | None,
    model_tag: str,
    cache_key: str,
) -> Path:
    """Resolve the on-disk ``.safetensors`` destination for calibrated IsoIndex gauges."""
    safe_tag = str(model_tag).replace("/", "_")
    filename = f"{safe_tag}-{cache_key[:24]}.safetensors"
    if kernel_cache is not None:
        return Path(kernel_cache) / "isoindex" / filename
    uid_suffix = f"-{os.geteuid()}" if hasattr(os, "geteuid") else ""
    return Path(tempfile.gettempdir()) / f"hyperflare-isoindex{uid_suffix}" / filename


def _write_atomic(target: Path, writer) -> bytes:
    """Write ``target`` atomically via a sibling temp file, returning the written bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp{target.suffix}")
    try:
        writer(tmp)
        payload = tmp.read_bytes()
        os.replace(tmp, target)
        return payload
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_local_gauge_file(target: Path, payload: bytes) -> None:
    """Ensure ``target`` exists and matches ``payload`` byte-for-byte via atomic replacement."""
    if target.is_file():
        try:
            if target.read_bytes() == payload:
                return
        except OSError:
            pass
    _write_atomic(target, lambda tmp: tmp.write_bytes(payload))


def apply_index_query_norm_rope(
    index_query: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    *,
    rms_norm_eps: float,
) -> torch.Tensor:
    """Apply Gemma zero-centered RMSNorm and partial RoPE to raw QSA ``index_query``.

    Matches Qwen4's ``q_layernorm`` and ``b12x.attention.qsa`` / ``isoindex`` query
    preparation on text-only 1D positions (all three MRoPE axes equal ``positions``).
    """
    import torch

    if index_query.ndim != 3 or index_query.shape[2] != 128:
        raise ValueError(
            f"index_query must have shape [N, H_I, 128], got {tuple(index_query.shape)}"
        )
    if index_query.shape[0] == 0:
        return torch.empty_like(index_query, dtype=torch.bfloat16)

    xf = index_query.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(rms_norm_eps))
    gain = 1.0 + q_norm_weight.to(device=xf.device, dtype=torch.float32)
    normed = (xf * inv_rms * gain).to(torch.bfloat16)

    half_rot = int(rope_cos.shape[1])
    rot_dim = half_rot * 2
    pos = positions.to(device=rope_cos.device, dtype=torch.long)
    c = rope_cos[pos].to(device=xf.device, dtype=torch.float32).unsqueeze(1)
    s = rope_sin[pos].to(device=xf.device, dtype=torch.float32).unsqueeze(1)

    x1 = normed[..., :half_rot].float()
    x2 = normed[..., half_rot:rot_dim].float()
    r1 = (x1 * c - x2 * s).to(torch.bfloat16)
    r2 = (x2 * c + x1 * s).to(torch.bfloat16)
    return torch.cat((r1, r2, normed[..., rot_dim:]), dim=-1).contiguous()


class _MmapPLEStager:
    """Stage compact FP8 or NVFP4 PLE rows from checkpoint files without a native Helios worker."""

    def __init__(
        self,
        sources: Sequence[Sequence[object]],
        *,
        weight_cols: int,
        scale_cols: int | None = None,
    ) -> None:
        import torch

        if len(sources) not in (1, 2):
            raise ValueError(f"PLE sources must have 1 (FP8) or 2 (NVFP4) planes, got {len(sources)}")
        if (len(sources) == 2) != (scale_cols is not None):
            raise ValueError("NVFP4 PLE staging requires both scale sources and scale_cols")
        if not sources[0]:
            raise ValueError("PLE weight sources must be non-empty")

        self.weight_cols = int(weight_cols)
        self.scale_cols = None if scale_cols is None else int(scale_cols)
        self._fds: list[int] = []
        self._mmaps: dict[Path, mmap.mmap] = {}
        self._weight_views: list[torch.Tensor] = []
        self._scale_views: list[torch.Tensor] | None = [] if self.scale_cols is not None else None

        first_nbytes = int(sources[0][0].nbytes)
        if first_nbytes % self.weight_cols != 0:
            raise ValueError("PLE shard byte size is not divisible by weight_cols")
        self.rows_per_plane = first_nbytes // self.weight_cols
        self.num_planes = len(sources[0])
        self.total_rows = self.rows_per_plane * self.num_planes

        try:
            with warnings.catch_warnings():
                # Read-only mmap views are strictly read-only gather sources; never mutated.
                warnings.filterwarnings(
                    "ignore",
                    message="The given buffer is not writable",
                    category=UserWarning,
                )
                for src in sources[0]:
                    mm = self._open_mmap(Path(src.path))
                    if int(src.nbytes) != self.rows_per_plane * self.weight_cols:
                        raise ValueError(f"unexpected PLE weight shard size {src.nbytes}")
                    view = torch.frombuffer(
                        mm, dtype=torch.uint8, count=int(src.nbytes), offset=int(src.offset)
                    ).view(self.rows_per_plane, self.weight_cols)
                    self._weight_views.append(view)

                if self.scale_cols is not None and self._scale_views is not None:
                    if len(sources[1]) != self.num_planes:
                        raise ValueError("PLE scale plane count must match weight plane count")
                    expected_scale_bytes = self.rows_per_plane * self.scale_cols
                    for src in sources[1]:
                        mm = self._open_mmap(Path(src.path))
                        if int(src.nbytes) != expected_scale_bytes:
                            raise ValueError(f"unexpected PLE scale shard size {src.nbytes}")
                        view = torch.frombuffer(
                            mm, dtype=torch.uint8, count=int(src.nbytes), offset=int(src.offset)
                        ).view(self.rows_per_plane, self.scale_cols)
                        self._scale_views.append(view)
        except BaseException:
            self.close()
            raise

    def _open_mmap(self, path: Path) -> mmap.mmap:
        resolved = path.resolve()
        existing = self._mmaps.get(resolved)
        if existing is not None:
            return existing
        fd = os.open(str(resolved), os.O_RDONLY)
        self._fds.append(fd)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        self._mmaps[resolved] = mm
        return mm

    def gather_rows(self, flat_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather compact CPU uint8 weight (and optional scale) rows for ``flat_ids``."""
        import torch

        ids = flat_ids.reshape(-1).to(device="cpu", dtype=torch.int64)
        count = int(ids.numel())
        out_w = torch.zeros((count, self.weight_cols), dtype=torch.uint8)
        out_s = (
            torch.zeros((count, self.scale_cols), dtype=torch.uint8)
            if self.scale_cols is not None
            else None
        )
        valid_mask = (ids >= 0) & (ids < self.total_rows)
        if not bool(valid_mask.any().item()):
            return out_w, out_s

        valid_dst = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        valid_ids = ids[valid_dst]
        planes = torch.div(valid_ids, self.rows_per_plane, rounding_mode="floor")
        local_rows = valid_ids - planes * self.rows_per_plane

        order = torch.argsort(planes)
        planes_sorted = planes[order]
        dst_sorted = valid_dst[order]
        rows_sorted = local_rows[order]
        unique_planes, counts = torch.unique_consecutive(planes_sorted, return_counts=True)

        offset = 0
        for plane_id, group_count in zip(unique_planes.tolist(), counts.tolist(), strict=True):
            end = offset + group_count
            dst_slice = dst_sorted[offset:end]
            src_slice = rows_sorted[offset:end]
            out_w[dst_slice] = self._weight_views[plane_id][src_slice]
            if out_s is not None and self._scale_views is not None:
                out_s[dst_slice] = self._scale_views[plane_id][src_slice]
            offset = end
        return out_w, out_s

    def stage_into_table(self, table, *, num_tokens: int) -> None:
        """Read ``table.hashes[:num_tokens]``, copy compact PLE rows to GPU, and record ``table.ready``."""
        import torch

        if num_tokens <= 0:
            table.ready.record(torch.cuda.current_stream(table.weights.device))
            return
        flat_ids = table.hashes[:num_tokens].reshape(-1).to(device="cpu", non_blocking=False)
        out_w, out_s = self.gather_rows(flat_ids)
        rows = out_w.shape[0]
        table.weights[:rows].copy_(out_w, non_blocking=False)
        if table.scales is not None and out_s is not None:
            table.scales[:rows].copy_(out_s, non_blocking=False)
        table.ready.record(torch.cuda.current_stream(table.weights.device))

    def close(self) -> None:
        # Release PyTorch views before closing mmaps so exported buffer counts drop to zero.
        self._weight_views.clear()
        if self._scale_views is not None:
            self._scale_views.clear()
        for mm in self._mmaps.values():
            mm.close()
        self._mmaps.clear()
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        for fd in self._fds:
            if fadvise is not None and dontneed is not None:
                try:
                    fadvise(fd, 0, 0, dontneed)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> _MmapPLEStager:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def fit_multidomain_gauges_from_doc_moments(
    per_layer_dom_docs: Mapping[int, Mapping[str, Sequence[IsoIndexMoments]]],
    *,
    qsa_layers: Iterable[int],
    domain_weights: Mapping[str, float] = DEFAULT_DOMAIN_WEIGHTS,
    rope_mode: str = DEFAULT_ROPE_MODE,
    reg_frac: float = DEFAULT_REG_FRAC,
    seed: int = DEFAULT_RADEMACHER_SEED,
    device: torch.device | str = "cpu",
) -> tuple[dict[int, IsoIndexGauge], dict[int, IsoIndexMoments]]:
    """Merge per-document moments per domain, apply decoupled NoPE/RoPE blending, and fit gauges."""
    from .isoindex import b12x_isoindex_module

    iso_mod = b12x_isoindex_module()
    gauges: dict[int, IsoIndexGauge] = {}
    final_moments: dict[int, IsoIndexMoments] = {}
    for li in tuple(int(layer) for layer in qsa_layers):
        dom_map = per_layer_dom_docs.get(li)
        if not dom_map:
            raise ValueError(f"missing calibration moments for QSA layer {li}")
        dom_merged = {
            dom: iso_mod.merge_gauge_moments(mlist, weights=None)
            for dom, mlist in dom_map.items()
            if mlist
        }
        if not dom_merged:
            raise ValueError(f"no calibration document moments collected for QSA layer {li}")
        all_domains_weighted = bool(domain_weights) and all(
            float(domain_weights.get(dom, 0.0)) > 0.0 for dom in dom_merged
        )
        # Restrict weights to present domains so partial-standard corpora do not fail validation.
        nope_w = (
            {dom: float(domain_weights[dom]) for dom in dom_merged}
            if all_domains_weighted
            else None
        )
        if rope_mode == "pool":
            rope_w = None
        elif rope_mode == "prose":
            rope_w = {"prose": 1.0} if "prose" in dom_merged else None
        elif rope_mode == "match_nope":
            rope_w = nope_w
        else:
            raise ValueError(f"unknown IsoIndex calibration rope_mode: {rope_mode!r}")

        blended = iso_mod.blend_domain_moments(
            dom_merged,
            nope_weights=nope_w,
            rope_weights=rope_w,
        )
        final_moments[li] = blended
        gauges[li] = iso_mod.fit_centered_bures_gauge_from_moments(
            blended,
            reg_frac=reg_frac,
            seed=seed,
            device=device,
        )
    return gauges, final_moments


def _tokenize_calibration_docs(
    snapshot: Path,
    docs: Sequence[Mapping[str, object]],
    *,
    max_doc_tokens: int,
) -> list[tuple[str, str, list[int]]]:
    from .checkpoint import frontend_asset_path

    tokenizer_file = frontend_asset_path(snapshot, "tokenizer.json")
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_file))
        encode_fn = lambda text: tok.encode(text, add_special_tokens=True).ids
    except ImportError:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_file.parent), local_files_only=True)
        encode_fn = lambda text: tok.encode(text, add_special_tokens=True)

    tokenized: list[tuple[str, str, list[int]]] = []
    for idx, rec in enumerate(docs):
        raw_dom = rec.get("domain")
        dom = "default" if raw_dom is None else str(raw_dom)
        doc_id = str(rec.get("doc_id", f"doc_{idx:02d}"))
        ids = list(encode_fn(str(rec["text"])))
        if max_doc_tokens > 0 and len(ids) > max_doc_tokens:
            ids = ids[:max_doc_tokens]
        doc_len = (len(ids) // GROUP_SIZE) * GROUP_SIZE
        if doc_len < GROUP_SIZE * 4:
            continue
        tokenized.append((doc_id, dom, ids[:doc_len]))
    if not tokenized:
        raise ValueError("no calibration documents met the minimum token length after tokenization")
    return tokenized


def _broadcast_object_from_rank0(payload: object, *, rank: int, group) -> object:
    if group is None:
        return payload
    import torch.distributed as dist

    box: list[object] = [payload if rank == 0 else None]
    dist.broadcast_object_list(box, src=0, group=group)
    return box[0]


def _run_on_rank0_and_broadcast(fn, *, rank: int, group):
    """Run ``fn()`` on rank 0 and broadcast ``(True, value)`` or propagate its error to all ranks."""
    if group is None:
        return fn() if rank == 0 else None
    if rank == 0:
        try:
            envelope: tuple[bool, object] = (True, fn())
        except Exception as exc:
            envelope = (False, f"{type(exc).__name__}: {exc}")
    else:
        envelope = (True, None)
    ok, payload = _broadcast_object_from_rank0(envelope, rank=rank, group=group)
    if not ok:
        raise RuntimeError(f"IsoIndex calibration failed on rank 0: {payload}")
    return payload


def _try_load_cached_gauge_bytes(path: Path, *, expected_layers: Iterable[int]) -> bytes | None:
    if not path.is_file():
        return None
    from .isoindex import b12x_isoindex_module

    try:
        b12x_isoindex_module().load_gauges(path, expected_layers=expected_layers, device="cpu")
        return path.read_bytes()
    except Exception:
        return None


def _reset_ple_table(table, device) -> None:
    import torch

    table.sequence = None
    table.timings = None
    table.weights.zero_()
    if table.scales is not None:
        table.scales.zero_()
    table.hashes.fill_(-1)
    table.mailbox.host_view.zero_()
    if table.prefetch_mailbox is not None:
        table.prefetch_mailbox.host_view.zero_()
    table.ready.record(torch.cuda.current_stream(device))


@contextmanager
def _calibration_transient_context(core_storage, device):
    """Route all calibration allocations into CoreStorage.transient() without touching persistent arenas."""
    import torch
    from ignition.preparation.persistent import _ACTIVE_STORAGE
    from ignition.preparation.tensor_metadata import _NUMERIC_STORAGE

    from hyperflare_recipes.components.weights import transient_storage_context

    with transient_storage_context(core_storage):
        cal_const_scope = None
        stack = ExitStack()
        try:
            if core_storage is not None:
                active_token = _ACTIVE_STORAGE.set(None)
                stack.callback(_ACTIVE_STORAGE.reset, active_token)
                numeric_token = _NUMERIC_STORAGE.set(None)
                stack.callback(_NUMERIC_STORAGE.reset, numeric_token)
                try:
                    from b12x._lib.device_constants import (
                        DeviceConstantScope,
                        persistent_constant_allocator,
                    )
                except ImportError:
                    pass
                else:
                    cal_const_scope = DeviceConstantScope(None)
                    stack.enter_context(
                        persistent_constant_allocator(None, scope=cal_const_scope)
                    )
            yield
        finally:
            if cal_const_scope is not None:
                cal_const_scope.clear()
            stack.close()
            # Release calibration frame references before CoreStorage.transient() checks for leaks.
            gc.collect()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)


def _prewarm_calibration_persistent_weights(
    weights,
    *,
    cal_chunk: int,
    shard_hyperconnections: bool,
    force_dense_a16: bool,
    world_size: int,
    device,
) -> None:
    """Materialize shared weight-tree persistent views before entering the transient calibration pool.

    ``PreparedHyperconnection`` and ``PreparedPLE`` lazily attach ``persistent_copy``
    views onto ``weights.tree`` modules for reuse across all prepared decoders.
    Materializing them while ``CoreStorage`` is active keeps them in the persistent
    arena instead of pinning allocations inside ``CoreStorage.transient()``.
    """
    from .hyperconnection import (
        embed_down_weff,
        normalization_gain,
        packed_down_projection,
        supports_sm121_hc_mxfp8_layer01,
    )
    from .ple import _ple_norm_gains, _supports_fused_ple_triton

    tree = getattr(weights, "tree", None)
    if tree is None:
        return
    language = tree.model.language_model
    g = weights.geometry
    for layer in language.layers:
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            mixer = getattr(layer, attr, None)
            if mixer is not None:
                normalization_gain(mixer)
                packed_down_projection(mixer)
    final_mixer = getattr(language, "hyper_connection_mixer", None)
    if final_mixer is not None and hasattr(final_mixer, "hc_norm"):
        normalization_gain(final_mixer)
    if len(language.layers) > 1:
        ple_mod = getattr(language.layers[1], "ple", None)
        if ple_mod is not None and _supports_fused_ple_triton(
            "prefill",
            device,
            1,
            allow_fused_triton=True,
            hidden_size=g.hidden_size,
        ):
            _ple_norm_gains(ple_mod)
    if len(language.layers) > 0 and world_size == 1 and not force_dense_a16:
        layer0_mixer = getattr(language.layers[0], "attn_hyper_connection", None)
        lowrank = g.hc_lowrank // world_size if shard_hyperconnections else g.hc_lowrank
        if (
            layer0_mixer is not None
            and getattr(layer0_mixer, "block_inject_weight", None) is not None
            and supports_sm121_hc_mxfp8_layer01(cal_chunk, g.hidden_size, lowrank, device)
        ):
            embed_down_weff(layer0_mixer)


def _run_export_time_calibration(
    *,
    manifest,
    config,
    weights,
    table,
    rotary,
    device,
    shard,
    collectives,
    collective,
    prefill_collective,
    coordinator,
    core_storage,
    tokenized_docs: Sequence[tuple[str, str, list[int]]],
    cal_max_doc_tokens: int,
    q_min_pos: int,
    q_stride: int,
    group=None,
    progress=None,
) -> tuple[dict[int, dict[str, list[IsoIndexMoments]]], dict[str, int], dict[str, int]]:
    import torch
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.scratch import ScratchArena
    from ignition.progress import phase

    from .attention import QSAState
    from .bootstrap import _decoder_collectives
    from .decoder import DecoderScratch, PreparedDecoder
    from .decoder_state import DecoderInputs, PreparedDecoderState
    from .isoindex import b12x_isoindex_module
    from .sampling import DeviceRequestState
    from .state import HybridStatePool
    from .tuning import base_session_namespace, preparation_session

    compute_gauge_moments = b12x_isoindex_module().compute_gauge_moments

    g = manifest.geometry
    cal_context = (int(cal_max_doc_tokens) // CALIBRATION_PAGE_SIZE) * CALIBRATION_PAGE_SIZE
    cal_context = max(CALIBRATION_PAGE_SIZE, cal_context)
    cal_pages = cal_context // CALIBRATION_PAGE_SIZE
    cal_chunk = min(4096, int(config.prefill_chunk_size), int(config.token_capacity), cal_context)
    cal_chunk = max(CALIBRATION_PAGE_SIZE, (cal_chunk // CALIBRATION_PAGE_SIZE) * CALIBRATION_PAGE_SIZE)
    cal_capacity = 4
    local_kv_heads = max(1, g.num_key_value_heads // shard.world_size)
    steering = getattr(weights, "steering", None)
    has_steering = steering is not None
    steering_hex = None if steering is None else steering.sha256.hex()
    rms_norm_eps = float(weights.tree.config.text_config.rms_norm_eps)
    comp_page_groups = CALIBRATION_PAGE_SIZE // GROUP_SIZE  # 16 groups/page

    _prewarm_calibration_persistent_weights(
        weights,
        cal_chunk=cal_chunk,
        shard_hyperconnections=bool(config.shard_hyperconnections),
        force_dense_a16=bool(config.force_dense_a16),
        world_size=shard.world_size,
        device=device,
    )

    per_layer_dom_docs: dict[int, dict[str, list[IsoIndexMoments]]] = {
        li: defaultdict(list) for li in g.qsa_layers
    }
    dom_tok_counts: dict[str, int] = defaultdict(int)
    dom_doc_counts: dict[str, int] = defaultdict(int)

    def _run_pass(stage) -> None:
        cal_session = None
        cal_decoder = None
        try:
            online_mxfp8 = bool(getattr(config, "online_mxfp8", False))
            with b12x_autotune_effort("off"):
                cal_session = preparation_session(
                    compile_workers=1,
                    autotune_effort="off",
                    native_dense_activations=config.native_dense_activations,
                    force_dense_a16=config.force_dense_a16,
                    moe_prefill_activation=config.moe_prefill_activation,
                    lock_gpu_clocks=False,
                    device=device,
                    checkpoint=g.name,
                    coordinator=coordinator,
                    namespace={
                        **base_session_namespace(
                            manifest=manifest,
                            config=config,
                            world_size=shard.world_size,
                            steering_sha256=steering_hex,
                        ),
                        **({"online_mxfp8": True} if online_mxfp8 else {}),
                        "isoindex_calibration": CALIBRATION_VERSION,
                    },
                    headroom_bytes=0,
                    benchmark_storage=None,
                )
                cal_session.__enter__()

                cal_pool = HybridStatePool.allocate(
                    2,
                    device,
                    speculative_tokens=0,
                    world_size=shard.world_size,
                    geometry=g,
                    page_size=CALIBRATION_PAGE_SIZE,
                    position_axes=3,
                    isoindex_lsb_bits=None,
                )
                cal_requests = DeviceRequestState.allocate(
                    device, vocab_size=g.vocab_size, capacity=cal_capacity
                )
                cal_inputs = DecoderInputs.allocate(
                    device,
                    context=cal_context,
                    tokens=cal_chunk,
                    capacity=cal_capacity,
                    steering=has_steering,
                    vision=False,
                    page_size=CALIBRATION_PAGE_SIZE,
                )
                cal_scratch = DecoderScratch.allocate(
                    cal_chunk,
                    device,
                    sample_rows=1,
                    world_size=shard.world_size,
                    hyperconnection_lowrank=(
                        g.hc_lowrank // shard.world_size
                        if config.shard_hyperconnections
                        else g.hc_lowrank
                    ),
                    geometry=g,
                    pack_gdn_ba=any("in_proj_qkvzba" in layer.attention for layer in weights.layers),
                    pack_router_and_gate=any(
                        layer.moe.router_and_gate is not None for layer in weights.layers
                    ),
                )
                cal_workspaces = ScratchArena(device, overlap=False)
                cal_cache = {
                    li: QSAState.allocate(
                        pages=cal_pages,
                        slots=cal_capacity + 1,
                        device=device,
                        page_size=CALIBRATION_PAGE_SIZE,
                        draft_tokens=0,
                        kv_heads=local_kv_heads,
                    )
                    for li in g.qsa_layers
                }
                cal_frame = torch.zeros(1, dtype=torch.int32, device=device)
                cal_sequence = torch.zeros(1, dtype=torch.int64, device=device)
                cal_timings = ReadinessTimings.allocate(cal_frame, 1)
                table.sequence = cal_sequence
                table.timings = cal_timings
                cal_completion = CompletionOutputs.allocate(
                    (2, cal_capacity, VECTOR_TOKENS_FIELD + 1), device=device
                )

                cal_state = PreparedDecoderState(
                    cal_inputs,
                    cal_requests,
                    cal_pool,
                    tokens=cal_chunk,
                    rows=1,
                    mode="prefill",
                    maintain_draft_state=False,
                )
                decoder_collectives = _decoder_collectives(
                    collectives,
                    mode="prefill",
                    capacity=cal_chunk,
                    collective=collective,
                    prefill_collective=prefill_collective,
                )
                cal_decoder = PreparedDecoder(
                    weights,
                    cal_scratch,
                    cal_state,
                    cal_cache,
                    rotary,
                    table,
                    cal_workspaces,
                    cal_completion,
                    cal_frame,
                    cal_sequence,
                    session=cal_session,
                    name=f"isoindex_cal_prefill{cal_chunk}",
                    max_cache_pages=cal_pages,
                    sample=False,
                    allow_last_layer_cache_only=False,
                    **decoder_collectives,
                )
                for li in g.qsa_layers:
                    if cal_decoder.layers[li][1].cache_only:
                        raise RuntimeError(
                            f"IsoIndex calibration layer {li} must not use cache_only attention"
                        )
                cal_decoder.functional(session=cal_session)
                cal_decoder.release_outputs()
                cal_session.register_scratch(cal_workspaces)
                cal_session.tune(show_progress=False)
                cal_workspaces.release_preparation()
                cal_scratch = None

            # Attach zero-overhead capture observers on rank 0 across all QSA layers.
            active_chunk_queries: dict[str, torch.Tensor | None] = {"idx": None, "pos": None}
            captured_q: dict[int, list[torch.Tensor]] = {li: [] for li in g.qsa_layers}
            if shard.rank == 0:
                for li in g.qsa_layers:
                    attn_op = cal_decoder.layers[li][1]
                    q_norm_w = attn_op.module.indexer.q_layernorm.weight.detach()

                    def _make_observer(layer_idx: int, norm_w: torch.Tensor):
                        def _observer(index_query: torch.Tensor, _metadata) -> None:
                            idx_t = active_chunk_queries["idx"]
                            pos_t = active_chunk_queries["pos"]
                            if idx_t is None or pos_t is None:
                                return
                            iq_sub = index_query.index_select(0, idx_t)
                            iq_post = apply_index_query_norm_rope(
                                iq_sub,
                                pos_t,
                                norm_w,
                                rotary.cos,
                                rotary.sin,
                                rms_norm_eps=rms_norm_eps,
                            )
                            captured_q[layer_idx].append(iq_post.to("cpu", non_blocking=False))

                        return _observer

                    attn_op._calibration_observer = _make_observer(li, q_norm_w)

            page_ids = torch.arange(cal_pages, dtype=torch.int32, device=device)
            cal_inputs.request_state_rows.zero_()
            cal_inputs.request_state_rows[0, 0] = 1
            cal_inputs.row_slot_ids.fill_(-1)
            cal_inputs.row_slot_ids[0] = 0
            cal_inputs.live_rows.fill_(1)
            cal_inputs.page_tables.fill_(-1)
            cal_inputs.page_tables[0, :cal_pages].copy_(page_ids)

            weight_cols = int(table.weights.shape[1])
            scale_cols = None if table.scales is None else int(table.scales.shape[1])
            with _MmapPLEStager(
                table.sources, weight_cols=weight_cols, scale_cols=scale_cols
            ) as stager:
                for doc_idx, (doc_id, dom, ids) in enumerate(tokenized_docs):
                    doc_len = len(ids)
                    doc_q_min = q_min_pos if doc_len > q_min_pos + q_stride else 0
                    doc_gen = doc_idx + 1

                    cal_pool.reset_for_preparation()
                    for li in g.qsa_layers:
                        st = cal_cache[li]
                        st.raw_k_ring.zero_()
                        st.raw_logical_positions.fill_(-1)
                        st.raw_rope_positions.fill_(-1)
                        st.raw_interval_start_positions.fill_(-1)

                    cal_requests.generation.zero_()
                    cal_requests.generation[0] = doc_gen
                    cal_requests.status.zero_()
                    cal_requests.status[0] = 1
                    cal_requests.error_code.zero_()
                    cal_requests.consumed_tokens.zero_()
                    cal_requests.pending_token.fill_(-1)
                    cal_requests.ple_history.fill_(EOS_TOKEN_ID)
                    cal_inputs.row_generations.zero_()
                    cal_inputs.row_generations[0] = doc_gen

                    for li in g.qsa_layers:
                        captured_q[li].clear()

                    for s0 in range(0, doc_len, cal_chunk):
                        chunk_len = min(cal_chunk, doc_len - s0)
                        chunk_ids = torch.tensor(ids[s0 : s0 + chunk_len], dtype=torch.int64)
                        cal_inputs.token_ids.fill_(EOS_TOKEN_ID)
                        cal_inputs.token_ids[:chunk_len].copy_(chunk_ids, non_blocking=False)
                        cal_inputs.query_lengths.zero_()
                        cal_inputs.query_lengths[0] = chunk_len

                        cal_sequence.add_(1)
                        if shard.rank == 0:
                            rel_idx = select_strided_query_indices(
                                s0, chunk_len, q_min_pos=doc_q_min, q_stride=q_stride
                            )
                            if rel_idx:
                                idx_t = torch.tensor(rel_idx, dtype=torch.long, device=device)
                                active_chunk_queries["idx"] = idx_t
                                active_chunk_queries["pos"] = idx_t + s0
                            else:
                                active_chunk_queries["idx"] = None
                                active_chunk_queries["pos"] = None

                        runtime = cal_state.begin_runtime()
                        cal_decoder.ple.embedding_lookup.publish(runtime.ple)
                        stager.stage_into_table(table, num_tokens=chunk_len)
                        cal_decoder(runtime)
                        del runtime
                        active_chunk_queries["idx"] = None
                        active_chunk_queries["pos"] = None

                    err = int(cal_requests.error_code[0].item())
                    consumed = int(cal_requests.consumed_tokens[0].item())
                    if err != 0 or consumed != doc_len:
                        raise RuntimeError(
                            f"IsoIndex calibration failed on {doc_id} (domain={dom}): "
                            f"error_code={err}, consumed={consumed} != {doc_len}"
                        )

                    def _collect_doc_moments() -> None:
                        n_groups = doc_len // GROUP_SIZE
                        n_pages_used = (n_groups + comp_page_groups - 1) // comp_page_groups
                        for li in g.qsa_layers:
                            if not captured_q[li]:
                                raise RuntimeError(
                                    f"IsoIndex calibration captured zero queries on layer {li} for {doc_id}"
                                )
                            q_cal = torch.cat(captured_q[li], dim=0).to(device)
                            k_comp = cal_cache[li].compressed_k_cache[:n_pages_used].reshape(-1, 128)[:n_groups]
                            m_doc = compute_gauge_moments(q_cal, k_comp).to("cpu")
                            per_layer_dom_docs[li][dom].append(m_doc)
                            captured_q[li].clear()
                            del q_cal, k_comp, m_doc

                    _run_on_rank0_and_broadcast(
                        _collect_doc_moments, rank=shard.rank, group=group
                    )

                    dom_tok_counts[dom] += doc_len
                    dom_doc_counts[dom] += 1
                    stage.update(advance=1)
        finally:
            if cal_decoder is not None:
                for li in g.qsa_layers:
                    attn_op = cal_decoder.layers[li][1]
                    if hasattr(attn_op, "_calibration_observer"):
                        delattr(attn_op, "_calibration_observer")
            _reset_ple_table(table, device)
            if cal_session is not None:
                cal_session.close()

    with phase(progress, "Calibrate IsoIndex gauges", total=len(tokenized_docs)) as stage, _calibration_transient_context(core_storage, device):
        _run_pass(stage)

    return per_layer_dom_docs, dict(dom_tok_counts), dict(dom_doc_counts)


def ensure_calibrated_gauges(
    *,
    manifest,
    config,
    weights,
    table,
    rotary,
    device,
    shard,
    collectives,
    collective,
    prefill_collective,
    coordinator,
    group,
    core_storage,
    tiered_enabled: bool = False,
    progress=None,
    corpus_path: Path | None = None,
    domain_weights: Mapping[str, float] = DEFAULT_DOMAIN_WEIGHTS,
    rope_mode: str = DEFAULT_ROPE_MODE,
    q_min_pos: int = DEFAULT_Q_MIN_POS,
    q_stride: int = DEFAULT_Q_STRIDE,
    max_doc_tokens: int = DEFAULT_MAX_DOC_TOKENS,
    reg_frac: float = DEFAULT_REG_FRAC,
    seed: int = DEFAULT_RADEMACHER_SEED,
) -> tuple[Path, bool]:
    """Return a validated calibrated ``.safetensors`` gauge path, generating it during export on cache miss."""
    from .isoindex import b12x_isoindex_module

    g = manifest.geometry
    resolved_corpus = calibration_corpus_path() if corpus_path is None else Path(corpus_path).expanduser()
    corpus_sha = calibration_corpus_sha256(resolved_corpus)
    cal_max_doc_tokens = effective_calibration_max_doc_tokens(
        int(config.context), max_doc_tokens=max_doc_tokens
    )
    tokenizer_sha256 = manifest.metadata_sha256.get("tokenizer.json")
    if tokenizer_sha256 is None:
        from .checkpoint import frontend_asset_path

        tok_path = frontend_asset_path(manifest.snapshot, "tokenizer.json")
        if tok_path.is_file():
            with tok_path.open("rb") as handle:
                tokenizer_sha256 = file_digest(handle, "sha256").hexdigest()
        else:
            tokenizer_sha256 = ""
    cache_key = calibration_cache_key(
        headers_sha256=manifest.headers_sha256,
        config_sha256=manifest.metadata_sha256["config.json"],
        tokenizer_sha256=tokenizer_sha256,
        corpus_sha256=corpus_sha,
        domain_weights=domain_weights,
        rope_mode=rope_mode,
        q_min_pos=q_min_pos,
        q_stride=q_stride,
        max_doc_tokens=cal_max_doc_tokens,
        reg_frac=reg_frac,
        seed=seed,
    )
    cache_path = calibration_cache_path(
        kernel_cache=config.kernel_cache,
        model_tag=g.name,
        cache_key=cache_key,
    )

    cached_bytes = _run_on_rank0_and_broadcast(
        lambda: _try_load_cached_gauge_bytes(cache_path, expected_layers=g.qsa_layers),
        rank=shard.rank,
        group=group,
    )
    if cached_bytes is not None:
        if shard.rank != 0:
            _ensure_local_gauge_file(cache_path, cached_bytes)
        return cache_path, True

    if tiered_enabled:
        raise RuntimeError(
            "export-time IsoIndex calibration cannot run eagerly with --enable-offload / --offload-only "
            "when no cached gauge file exists; calibrate once without offload to populate the gauge cache"
        )

    docs = load_calibration_mix(resolved_corpus)
    tokenized_docs = _tokenize_calibration_docs(
        manifest.snapshot, docs, max_doc_tokens=cal_max_doc_tokens
    )
    per_layer_dom_docs, dom_tok_counts, dom_doc_counts = _run_export_time_calibration(
        manifest=manifest,
        config=config,
        weights=weights,
        table=table,
        rotary=rotary,
        device=device,
        shard=shard,
        collectives=collectives,
        collective=collective,
        prefill_collective=prefill_collective,
        coordinator=coordinator,
        core_storage=core_storage,
        tokenized_docs=tokenized_docs,
        cal_max_doc_tokens=cal_max_doc_tokens,
        q_min_pos=q_min_pos,
        q_stride=q_stride,
        group=group,
        progress=progress,
    )

    def _fit_and_save() -> bytes:
        save_gauges = b12x_isoindex_module().save_gauges
        gauges, _ = fit_multidomain_gauges_from_doc_moments(
            per_layer_dom_docs,
            qsa_layers=g.qsa_layers,
            domain_weights=domain_weights,
            rope_mode=rope_mode,
            reg_frac=reg_frac,
            seed=seed,
            device="cpu",
        )
        metadata = {
            "calibration_version": str(CALIBRATION_VERSION),
            "calibration_source": resolved_corpus.name,
            "corpus_sha256": corpus_sha,
            "checkpoint_headers_sha256": manifest.headers_sha256,
            "checkpoint_config_sha256": manifest.metadata_sha256["config.json"],
            "checkpoint_tokenizer_sha256": tokenizer_sha256,
            "model_tag": g.name,
            "rope_mode": rope_mode,
            "domain_weights": json.dumps(dict(domain_weights), sort_keys=True),
            "domain_tokens": json.dumps(dom_tok_counts, sort_keys=True),
            "domain_docs": json.dumps(dom_doc_counts, sort_keys=True),
            "q_min_pos": str(q_min_pos),
            "q_stride": str(q_stride),
            "max_doc_tokens": str(cal_max_doc_tokens),
            "reg_frac": str(reg_frac),
            "seed": str(seed),
        }
        return _write_atomic(
            cache_path, lambda tmp_path: save_gauges(gauges, tmp_path, metadata=metadata)
        )

    saved_bytes = _run_on_rank0_and_broadcast(_fit_and_save, rank=shard.rank, group=group)
    assert isinstance(saved_bytes, bytes)
    if shard.rank != 0:
        _ensure_local_gauge_file(cache_path, saved_bytes)
    return cache_path, False


__all__ = [
    "BUNDLED_CALIBRATION_CORPUS",
    "BUNDLED_CALIBRATION_LICENSES",
    "CALIBRATION_PAGE_SIZE",
    "CALIBRATION_VERSION",
    "DEFAULT_DOMAIN_WEIGHTS",
    "DEFAULT_MAX_DOC_TOKENS",
    "DEFAULT_Q_MIN_POS",
    "DEFAULT_Q_STRIDE",
    "DEFAULT_RADEMACHER_SEED",
    "DEFAULT_REG_FRAC",
    "DEFAULT_ROPE_MODE",
    "apply_index_query_norm_rope",
    "calibration_cache_key",
    "calibration_cache_path",
    "calibration_corpus_path",
    "calibration_corpus_sha256",
    "effective_calibration_max_doc_tokens",
    "ensure_calibrated_gauges",
    "fit_multidomain_gauges_from_doc_moments",
    "load_calibration_mix",
    "select_strided_query_indices",
]
