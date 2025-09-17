"""Model loading utilities."""

import torch
import logging
from typing import Optional, Dict, Any, Union
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformer_lens import HookedTransformer
from pathlib import Path

from config.model_configs import get_model_config, MODEL_ALIAS_TO_NAME
from .device_manager import DeviceManager

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading and configuration of language models."""

    def __init__(self, device_manager: DeviceManager):
        """
        Initialize model loader.

        Args:
            device_manager: DeviceManager instance for GPU handling
        """
        self.device_manager = device_manager

    def load_transformers_model(
        self,
        model_name: str,
        torch_dtype: Union[str, torch.dtype] = torch.float16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        **kwargs
    ) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Load a HuggingFace transformers model.

        Args:
            model_name: Model name or path
            torch_dtype: Data type for model weights
            load_in_8bit: Whether to load in 8-bit precision
            load_in_4bit: Whether to load in 4-bit precision
            trust_remote_code: Whether to trust remote code
            **kwargs: Additional arguments for model loading

        Returns:
            Tuple of (model, tokenizer)
        """
        logger.info(f"Loading transformers model: {model_name}")

        # Convert torch_dtype if it's a string
        if isinstance(torch_dtype, str):
            dtype_map = {
                'float16': torch.float16,
                'bfloat16': torch.bfloat16,
                'float32': torch.float32
            }
            torch_dtype = dtype_map.get(torch_dtype, torch.float16)

        # Set up device map for multi-GPU
        device_map = None
        if self.device_manager.use_multi_gpu and len(self.device_manager.available_devices) > 1:
            device_map = "auto"

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            **kwargs
        )

        # Set padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load model
        model_kwargs = {
            'torch_dtype': torch_dtype,
            'device_map': device_map,
            'trust_remote_code': trust_remote_code,
            **kwargs
        }

        if load_in_8bit:
            model_kwargs['load_in_8bit'] = True
        elif load_in_4bit:
            model_kwargs['load_in_4bit'] = True

        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

        # Move to device if not using device_map
        if device_map is None:
            model = model.to(self.device_manager.primary_device)

        logger.info(f"Model loaded successfully on device(s): {self.device_manager.available_devices}")

        return model, tokenizer

    def load_hooked_transformer(
        self,
        model_name: str,
        torch_dtype: Union[str, torch.dtype] = torch.float16,
        **kwargs
    ) -> HookedTransformer:
        """
        Load a TransformerLens HookedTransformer.

        Args:
            model_name: Model name or path
            torch_dtype: Data type for model weights
            **kwargs: Additional arguments for model loading

        Returns:
            HookedTransformer instance
        """
        logger.info(f"Loading HookedTransformer: {model_name}")

        # Convert torch_dtype if it's a string
        if isinstance(torch_dtype, str):
            dtype_map = {
                'float16': torch.float16,
                'bfloat16': torch.bfloat16,
                'float32': torch.float32
            }
            torch_dtype = dtype_map.get(torch_dtype, torch.float16)

        # Set up device map for multi-GPU
        device_map = None
        if self.device_manager.use_multi_gpu and len(self.device_manager.available_devices) > 1:
            device_map = "auto"

        model_kwargs = {
            'torch_dtype': torch_dtype,
            'device_map': device_map,
            **kwargs
        }

        model = HookedTransformer.from_pretrained_no_processing(model_name, **model_kwargs)

        # Set up attention result usage
        model.set_use_attn_result(True)

        # Configure tokenizer
        if hasattr(model, 'tokenizer'):
            model.tokenizer.padding_side = 'left'
            if model.tokenizer.pad_token is None:
                model.tokenizer.pad_token = model.tokenizer.eos_token

        # Move to device if not using device_map
        if device_map is None:
            model = model.to(self.device_manager.primary_device)

        logger.info(f"HookedTransformer loaded successfully")

        return model

    def load_model_by_alias(
        self,
        model_alias: str,
        model_type: str = "hooked",
        **kwargs
    ) -> Union[HookedTransformer, tuple[AutoModelForCausalLM, AutoTokenizer]]:
        """
        Load model by alias with appropriate configuration.

        Args:
            model_alias: Model alias (e.g., 'gemma-2-2b')
            model_type: Type of model to load ('hooked' or 'transformers')
            **kwargs: Additional arguments for model loading

        Returns:
            Model instance (and tokenizer if transformers)
        """
        model_config = get_model_config(model_alias)
        model_name = model_config['model_name']

        if model_type == "hooked":
            return self.load_hooked_transformer(model_name, **kwargs)
        elif model_type == "transformers":
            return self.load_transformers_model(model_name, **kwargs)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def get_model_info(self, model: Union[HookedTransformer, AutoModelForCausalLM]) -> Dict[str, Any]:
        """
        Get information about a loaded model.

        Args:
            model: Loaded model instance

        Returns:
            Dictionary with model information
        """
        info = {}

        if isinstance(model, HookedTransformer):
            config = model.cfg
            info.update({
                'model_type': 'HookedTransformer',
                'n_layers': config.n_layers,
                'n_heads': config.n_heads,
                'd_model': config.d_model,
                'd_head': config.d_head,
                'd_mlp': config.d_mlp,
                'n_ctx': config.n_ctx,
                'vocab_size': config.d_vocab,
                'act_fn': config.act_fn,
            })
        else:
            config = model.config
            info.update({
                'model_type': 'transformers',
                'num_hidden_layers': getattr(config, 'num_hidden_layers', None),
                'num_attention_heads': getattr(config, 'num_attention_heads', None),
                'hidden_size': getattr(config, 'hidden_size', None),
                'intermediate_size': getattr(config, 'intermediate_size', None),
                'max_position_embeddings': getattr(config, 'max_position_embeddings', None),
                'vocab_size': getattr(config, 'vocab_size', None),
            })

        # Get parameter count
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        info.update({
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'memory_footprint_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
        })

        return info

    def estimate_memory_usage(self, model_name: str, sequence_length: int = 512) -> float:
        """
        Estimate memory usage for a model.

        Args:
            model_name: Model name or alias
            sequence_length: Input sequence length

        Returns:
            Estimated memory usage in GB
        """
        # Get model config without loading the model
        try:
            config = AutoConfig.from_pretrained(model_name)

            # Rough estimation based on model parameters
            vocab_size = getattr(config, 'vocab_size', 50000)
            hidden_size = getattr(config, 'hidden_size', 768)
            num_layers = getattr(config, 'num_hidden_layers', 12)

            # Parameter memory (assuming float16)
            param_memory = (vocab_size * hidden_size + num_layers * hidden_size**2 * 8) * 2 / 1e9

            # Activation memory (rough estimate)
            activation_memory = sequence_length * hidden_size * num_layers * 4 / 1e9

            total_memory = param_memory + activation_memory

            logger.info(f"Estimated memory usage for {model_name}: {total_memory:.2f} GB")
            return total_memory

        except Exception as e:
            logger.warning(f"Could not estimate memory for {model_name}: {e}")
            return 8.0  # Default estimate


def create_model_loader(device_manager: DeviceManager) -> ModelLoader:
    """
    Create and return a ModelLoader instance.

    Args:
        device_manager: DeviceManager instance

    Returns:
        Configured ModelLoader instance
    """
    return ModelLoader(device_manager)