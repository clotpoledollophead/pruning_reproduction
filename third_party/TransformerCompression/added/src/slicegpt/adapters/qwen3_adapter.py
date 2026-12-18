# Qwen3 adapter for SliceGPT (added for the pruning_reproduction study; not part of upstream).
# Modeled on llama_adapter.py, updated for the transformers>=4.53 decoder-layer API.
# Qwen3 = Llama-style block + per-head RMSNorm on q/k (q_norm/k_norm). Those norms act on head_dim,
# not on the residual stream, so SliceGPT's rotation of the hidden dimension leaves them untouched.

import torch
from torch import FloatTensor, Tensor, matmul
from torch.nn import Linear, Module
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3RMSNorm

from slicegpt.model_adapter import LayerAdapter, ModelAdapter


class Qwen3ResidualRMSNorm(Qwen3RMSNorm):
    """Marker subclass for the residual-stream norms (input/post-attention/final). SliceGPT folds and replaces
    every module of `original_layer_norm_type`; Qwen3's per-head q_norm/k_norm are also Qwen3RMSNorm but act on
    head_dim and must be kept, so only norms re-typed to this subclass are touched."""


def _mark_residual_norm(norm: Qwen3RMSNorm) -> Qwen3RMSNorm:
    norm.__class__ = Qwen3ResidualRMSNorm
    return norm


def _mark_layer_norms(layer: Qwen3DecoderLayer) -> None:
    _mark_residual_norm(layer.input_layernorm)
    _mark_residual_norm(layer.post_attention_layernorm)


def _mark_model_norms(model: Qwen3ForCausalLM) -> None:
    for layer in model.model.layers:
        _mark_layer_norms(layer)
    _mark_residual_norm(model.model.norm)


class CompressedQwen3DecoderLayer(Qwen3DecoderLayer):
    """Qwen3DecoderLayer with SliceGPT's shortcut_Q rotations on the residual paths."""

    def forward(self, hidden_states: Tensor, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        if self.attn_shortcut_Q is not None:
            hidden_states = matmul(residual, self.attn_shortcut_Q) + hidden_states
        else:
            hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.mlp_shortcut_Q is not None:
            hidden_states = matmul(residual, self.mlp_shortcut_Q) + hidden_states
        else:
            hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        return outputs


class Qwen3LayerAdapter(LayerAdapter):
    def __init__(self, layer: Qwen3DecoderLayer) -> None:
        super().__init__()
        self._layer = layer

    @property
    def layer(self) -> Module:
        return self._layer

    @property
    def hidden_states_args_position(self) -> int:
        return 0

    @property
    def hidden_states_output_position(self) -> int:
        return 0

    def get_first_layernorm(self) -> Module:
        return self.layer.input_layernorm

    def get_second_layernorm(self) -> Module:
        return self.layer.post_attention_layernorm

    def get_attention_inputs(self) -> list[Linear]:
        return [self.layer.self_attn.q_proj, self.layer.self_attn.k_proj, self.layer.self_attn.v_proj]

    def get_attention_output(self) -> Linear:
        return self.layer.self_attn.o_proj

    def get_mlp_inputs(self) -> list[Linear]:
        return [self.layer.mlp.gate_proj, self.layer.mlp.up_proj]

    def get_mlp_output(self) -> Linear:
        return self.layer.mlp.down_proj


class Qwen3ModelAdapter(ModelAdapter):
    def __init__(self, model: Qwen3ForCausalLM) -> None:
        super().__init__()
        self._model = model

    @property
    def model(self) -> Module:
        return self._model

    @property
    def config(self) -> PretrainedConfig:
        return self._model.config

    @property
    def config_type(self) -> type:
        return Qwen3Config

    @property
    def parallel_blocks(self) -> bool:
        return False

    @property
    def seqlen(self) -> int:
        return self.config.max_position_embeddings

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def should_bake_mean_into_linear(self) -> bool:
        return False

    @property
    def original_layer_type(self) -> type:
        return Qwen3DecoderLayer

    @property
    def original_layer_norm_type(self) -> type:
        return Qwen3ResidualRMSNorm

    @property
    def layer_adapter_type(self) -> type:
        return Qwen3LayerAdapter

    @property
    def compressed_layer_type(self) -> type:
        return CompressedQwen3DecoderLayer

    @property
    def use_cache(self) -> bool:
        return self.config.use_cache

    @use_cache.setter
    def use_cache(self, value: bool) -> None:
        self.config.use_cache = value

    def compute_output_logits(self, input_ids: Tensor) -> FloatTensor:
        return self.model(input_ids=input_ids).logits

    def convert_layer_to_compressed(self, layer: Module, layer_idx: int | None) -> Module:
        compressed_layer = self.compressed_layer_type(self.config, layer_idx).to(self.config.torch_dtype)
        compressed_layer.load_state_dict(layer.state_dict(), strict=True)
        _mark_layer_norms(compressed_layer)
        return compressed_layer

    def get_layers(self) -> list[LayerAdapter]:
        return [self.layer_adapter_type(layer) for layer in self.model.model.layers]

    def get_raw_layer_at(self, index: int) -> Module:
        return self.model.model.layers[index]

    def set_raw_layer_at(self, index: int, new_layer: Module) -> None:
        self.model.model.layers[index] = new_layer

    def get_embeddings(self) -> list[Module]:
        return [self.model.model.embed_tokens]

    def get_pre_head_layernorm(self) -> Module:
        norm = self.model.model.norm
        assert isinstance(norm, self.original_layer_norm_type)
        return norm

    def get_lm_head(self) -> Linear:
        return self.model.lm_head

    def post_init(self, tokenizer: PreTrainedTokenizerBase) -> None:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.config.pad_token_id = tokenizer.pad_token_id

    @staticmethod
    def _untie(model: Qwen3ForCausalLM) -> None:
        # SliceGPT rotates the embedding (output side) and lm_head (input side) with the same Q but
        # applies it on different sides; tied weights would get rotated twice. Give lm_head its own copy.
        if model.config.tie_word_embeddings:
            model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
            model.config.tie_word_embeddings = False

    @staticmethod
    def _matches(model_name: str) -> bool:
        return "qwen3" in model_name.lower()

    @classmethod
    def _from_pretrained(cls, model_name, model_path, *, dtype=torch.float16, local_files_only=False, token=None):
        if not cls._matches(model_name):
            return None
        model = Qwen3ForCausalLM.from_pretrained(model_path, torch_dtype=dtype, token=token,
                                                 local_files_only=local_files_only)
        model.config.torch_dtype = dtype
        cls._untie(model)
        _mark_model_norms(model)
        return Qwen3ModelAdapter(model)

    @classmethod
    def _from_uninitialized(cls, model_name, model_path, *, dtype=torch.float16, local_files_only=False, token=None):
        if not cls._matches(model_name):
            return None

        class UninitializedQwen3ForCausalLM(Qwen3ForCausalLM):
            def _init_weights(self, _) -> None:
                pass

        config = Qwen3Config.from_pretrained(model_path, torch_dtype=dtype, token=token,
                                             local_files_only=local_files_only)
        config.tie_word_embeddings = False
        model = UninitializedQwen3ForCausalLM(config).to(dtype=dtype)
        _mark_model_norms(model)
        return Qwen3ModelAdapter(model)
