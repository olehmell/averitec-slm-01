"""Axolotl plugin: Liger fused linear cross-entropy for Qwen3_5ForConditionalGeneration.

Axolotl 0.21.1 loads Qwen3.5 checkpoints through the multimodal class, while its Liger integration patches only
Qwen3_5ForCausalLM. A packed 16,384-token row with the 248k vocabulary would need about 15 GiB for fp32 logits on a
40 GB A100. This plugin computes the training loss from the final hidden states with LigerForCausalLMLoss, so logits
are never materialised, and keeps the multimodal class whose adapter keys (".language_model.") SGLang serves.

Recipe: plugins: [axolotl_flce.FusedLossPlugin], with this file's folder on PYTHONPATH.
"""

from __future__ import annotations

from axolotl.integrations.base import BasePlugin

LOSS_KEYS = ("num_items_in_batch", "ignore_index", "shift_labels")


def patch() -> None:
    from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    cls = modeling.Qwen3_5ForConditionalGeneration
    if getattr(cls.forward, "_aeo_flce", False):
        return
    original = cls.forward

    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        if not (self.training and labels is not None):
            return original(self, input_ids=input_ids, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        loss_kwargs = {key: kwargs.pop(key) for key in LOSS_KEYS if key in kwargs}
        outputs = self.model(input_ids=input_ids, **kwargs)
        loss = LigerForCausalLMLoss(hidden_states=outputs[0], lm_head_weight=self.lm_head.weight, labels=labels,
                                    hidden_size=self.config.text_config.hidden_size, **loss_kwargs)
        return modeling.Qwen3_5CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values,
                                                      rope_deltas=outputs.rope_deltas)

    forward._aeo_flce = True
    cls.forward = forward
    print("fused-loss plugin: patched Qwen3_5ForConditionalGeneration.forward", flush=True)


class FusedLossPlugin(BasePlugin):
    def pre_model_load(self, cfg):
        patch()

    def post_model_build(self, cfg, model):
        # a later Axolotl patch replacing forward would silently bring the 15 GiB logits back
        if not getattr(type(model).forward, "_aeo_flce", False):
            raise RuntimeError(f"fused-loss plugin: {type(model).__name__}.forward is not the fused-loss forward")
        print(f"fused-loss plugin: active on {type(model).__name__}", flush=True)
