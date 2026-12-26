"""Qwen4 MoE (``qwen4_moe``): the released name of the Qwen4-Exp architecture."""

from typing import ClassVar

from sglang.srt.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

# Every architecture-keyed policy in the tree (overrides, pools, MTP draft
# rewrite, processors) is registered under the Qwen4-Exp entry class.
_ARCHITECTURE_ALIASES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}


# Explicit __init__ on every class: transformers >= 5.5.3 generates one for a
# subclass without it, which skips the parent's (routing defaults, the
# rope_parameters translation).
class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs: ClassVar = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }

    def __init__(self, architectures=None, **kwargs):
        if architectures is not None:
            unknown = [a for a in architectures if a not in _ARCHITECTURE_ALIASES]
            if unknown:
                raise ValueError(
                    f"qwen4_moe checkpoint declares unsupported architectures {unknown}; "
                    f"supported: {sorted(_ARCHITECTURE_ALIASES)}"
                )
            architectures = [_ARCHITECTURE_ALIASES[a] for a in architectures]
        super().__init__(architectures=architectures, **kwargs)
