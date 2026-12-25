# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Disposable Qwen storage cleared before publishing a runtime core."""

from ignition.preparation.disposable import storage_ranges


def disposable_ranges(*, cache):
    values = []
    for state in cache.values():
        page_fields = getattr(
            state,
            "PAGE_FIELDS",
            ("main_k_cache", "main_v_cache", "compressed_k_cache"),
        )
        values.extend(getattr(state, name) for name in page_fields)
        values.append(state.raw_k_ring)
    return storage_ranges(values)
