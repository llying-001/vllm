# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which DSA indexer caches count as the MTP draft's on ROCm: those keep FP8
when the target layers use the MXFP4 indexer cache."""

from types import SimpleNamespace

import pytest

from vllm.models.deepseek_v32.amd.rocm import _is_mtp_draft_layer


def _config(architectures, num_hidden_layers=78):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=architectures,
            hf_text_config=SimpleNamespace(num_hidden_layers=num_hidden_layers),
        )
    )


@pytest.mark.parametrize(
    ("architectures", "prefix", "expected"),
    [
        # Target model: decoder layers 0..77 are the target's, 78 is the NextN layer.
        (["GlmMoeDsaForCausalLM"], "model.layers.0.self_attn.indexer.k_cache", False),
        (["GlmMoeDsaForCausalLM"], "model.layers.77.self_attn.indexer.k_cache", False),
        (["GlmMoeDsaForCausalLM"], "model.layers.78.self_attn.indexer.k_cache", True),
        # The draft model built from the MTP config.
        (["DeepseekV32MTPModel"], "model.layers.78.self_attn.indexer.k_cache", True),
        (["DeepseekV32MTPModel"], "model.layers.0.self_attn.indexer.k_cache", True),
        # No layer index in the prefix: only the architecture decides.
        (["DeepseekV32ForCausalLM"], "indexer.k_cache", False),
    ],
)
def test_is_mtp_draft_layer(architectures, prefix, expected):
    assert _is_mtp_draft_layer(_config(architectures), prefix) is expected
