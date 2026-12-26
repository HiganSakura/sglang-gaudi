"""A ``qwen4_moe`` checkpoint (Qwen/Qwen4-35B-A3B) loads through the Qwen4-Exp registrations.

Plain ``unittest`` so the file also runs in the Gaudi host's interpreter, which cannot import
``sglang.test.test_utils``.
"""

import json
import os
import unittest
from tempfile import TemporaryDirectory

from sglang.srt.configs.model_config import is_multimodal_model, is_qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _qwen4_moe_checkpoint_config() -> dict:
    """Qwen/Qwen4-35B-A3B's config.json with the widths shrunk; keys and nesting as released."""
    layer_types = ["linear_attention"] * 3 + ["full_attention"]
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "language_model_only": False,
        "model_type": "qwen4_moe",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 248044,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 8,
            "head_dim": 16,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 64,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 16,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "initializer_range": 0.02,
            "layer_types": layer_types * 2,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_value_head_dim": 8,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 32,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": 10000000,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000,
            "num_attention_heads": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 8,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "output_router_logits": False,
            "pad_token_id": None,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 64,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 32,
            "split_ngram_parts": 128,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 248320,
        },
        "tie_word_embeddings": False,
        "video_token_id": 248057,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 32,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "model_type": "qwen4_moe_vision",
            "num_heads": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053,
    }


class TestQwen4MoeConfig(unittest.TestCase):
    def _load(self, config: dict):
        from sglang.srt.utils.hf_transformers.config import get_config

        with TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, "config.json"), "w") as f:
                json.dump(config, f)
            return get_config(model_dir, trust_remote_code=False)

    def test_checkpoint_config_loads_as_the_qwen4_exp_architecture(self):
        """A ``qwen4_moe`` checkpoint must land on everything registered for Qwen4-Exp:
        the entry class by architecture name, the MoE block by text model type, QSA by the indexer keys."""
        from sglang.srt.configs.qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
        from sglang.srt.models.qwen3_5 import _QWEN3_5_MOE_TEXT_MODEL_TYPES

        config = self._load(_qwen4_moe_checkpoint_config())

        self.assertIsInstance(config, Qwen4MoeConfig)
        self.assertEqual(config.architectures, ["Qwen4ExpForConditionalGeneration"])
        self.assertTrue(is_qwen4_exp(config))
        self.assertTrue(is_multimodal_model(config.architectures))
        text_config = config.text_config
        self.assertIsInstance(text_config, Qwen4MoeTextConfig)
        self.assertIn(text_config.model_type, _QWEN3_5_MOE_TEXT_MODEL_TYPES)
        self.assertEqual(
            text_config.layers_block_type,
            (["linear_attention"] * 3 + ["attention"]) * 2,
        )
        # ple_layer_ids is 1-based: the PLE sits in front of layer index 1.
        self.assertEqual(text_config.short_conv_layer_ids, [1])
        self.assertEqual(text_config.hc_mult, 4)
        profile = parse_qsa_profile(config)
        self.assertEqual((profile.budget, profile.block_topk), (2048, 512))
        self.assertEqual(config.vision_config.out_hidden_size, 64)

    def test_text_config_runs_the_qwen4_exp_constructor(self):
        """The released config.json omits norm_topk_prob and spells rope as rope_parameters;
        a text config built without the parent constructor has neither the default nor the translation."""
        text_config = self._load(_qwen4_moe_checkpoint_config()).text_config
        released_rope = _qwen4_moe_checkpoint_config()["text_config"]["rope_parameters"]

        self.assertTrue(text_config.norm_topk_prob)
        self.assertEqual(text_config.rope_theta, released_rope["rope_theta"])
        self.assertEqual(
            text_config.partial_rotary_factor, released_rope["partial_rotary_factor"]
        )
        self.assertEqual(
            text_config.rope_scaling["mrope_section"], released_rope["mrope_section"]
        )

    def test_unknown_architecture_is_refused(self):
        config = _qwen4_moe_checkpoint_config()
        config["architectures"] = ["Qwen4MoeForCausalLM"]
        with self.assertRaisesRegex(ValueError, "unsupported architectures"):
            self._load(config)


if __name__ == "__main__":
    unittest.main()
