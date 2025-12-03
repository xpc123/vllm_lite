"""Model loader for loading HuggingFace models.

This module provides functionality to load pretrained language models
from HuggingFace's transformers library with proper device placement
and memory management.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from typing import Optional, Tuple
import logging

from vllm_lite.config import ModelConfig, DeviceConfig

logger = logging.getLogger(__name__)


class ModelLoader:
    """Loads and manages HuggingFace transformer models."""
    
    def __init__(
        self,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ):
        """Initialize the model loader.
        
        Args:
            model_config: Configuration for the model.
            device_config: Configuration for device placement.
        """
        self.model_config = model_config
        self.device_config = device_config
        self.device = self._get_device()
    
    def _get_device(self) -> torch.device:
        """Get the torch device based on configuration."""
        if self.device_config.device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA not available, falling back to CPU")
                return torch.device("cpu")
            return torch.device(f"cuda:{self.device_config.device_id}")
        return torch.device("cpu")
    
    def load_model(self) -> torch.nn.Module:
        """Load the model from HuggingFace.
        
        Returns:
            The loaded PyTorch model.
        """
        logger.info(f"Loading model: {self.model_config.model}")
        
        # Load model configuration
        config = AutoConfig.from_pretrained(
            self.model_config.model,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        
        # Update model config with actual values from HF config
        if hasattr(config, 'hidden_size'):
            self.model_config.hidden_size = config.hidden_size
        if hasattr(config, 'num_attention_heads'):
            self.model_config.num_attention_heads = config.num_attention_heads
        if hasattr(config, 'num_hidden_layers'):
            self.model_config.num_hidden_layers = config.num_hidden_layers
        if hasattr(config, 'num_key_value_heads'):
            self.model_config.num_key_value_heads = config.num_key_value_heads
        else:
            # For models without GQA, num_kv_heads = num_heads
            self.model_config.num_key_value_heads = config.num_attention_heads
        
        # Determine dtype
        dtype = self._get_dtype()
        
        # Load model
        logger.info(f"Loading model to {self.device} with dtype {dtype}")
        model = AutoModelForCausalLM.from_pretrained(
            self.model_config.model,
            torch_dtype=dtype,
            trust_remote_code=self.model_config.trust_remote_code,
            low_cpu_mem_usage=True,
        )
        
        # Move to device
        model = model.to(self.device)
        model.eval()
        
        logger.info("Model loaded successfully")
        return model
    
    def load_tokenizer(self) -> AutoTokenizer:
        """Load the tokenizer from HuggingFace.
        
        Returns:
            The loaded tokenizer.
        """
        logger.info(f"Loading tokenizer: {self.model_config.model}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_config.model,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        
        # Ensure pad token is set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        logger.info("Tokenizer loaded successfully")
        return tokenizer
    
    def load_model_and_tokenizer(self) -> Tuple[torch.nn.Module, AutoTokenizer]:
        """Load both model and tokenizer.
        
        Returns:
            Tuple of (model, tokenizer).
        """
        model = self.load_model()
        tokenizer = self.load_tokenizer()
        return model, tokenizer
    
    def _get_dtype(self) -> torch.dtype:
        """Get the dtype for model loading."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "auto": torch.float16 if self.device.type == "cuda" else torch.float32,
        }
        return dtype_map.get(self.model_config.dtype, torch.float16)
