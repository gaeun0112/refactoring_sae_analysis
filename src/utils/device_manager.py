"""Device management utilities for multi-GPU setups."""

import torch
import logging
from typing import List, Dict, Optional, Union
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class DeviceManager:
    """Manages GPU devices and memory allocation."""

    def __init__(self, device_ids: List[int] = None, use_multi_gpu: bool = False):
        """
        Initialize device manager.

        Args:
            device_ids: List of GPU device IDs to use
            use_multi_gpu: Whether to use multiple GPUs
        """
        self.device_ids = device_ids or [0]
        self.use_multi_gpu = use_multi_gpu
        self.available_devices = self._get_available_devices()
        self.primary_device = self._get_primary_device()

        logger.info(f"DeviceManager initialized with devices: {self.device_ids}")
        logger.info(f"Primary device: {self.primary_device}")

    def _get_available_devices(self) -> List[int]:
        """Get list of available GPU devices."""
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU")
            return []

        available = list(range(torch.cuda.device_count()))

        # Filter requested devices to only available ones
        valid_devices = [d for d in self.device_ids if d in available]

        if not valid_devices:
            logger.warning(f"Requested devices {self.device_ids} not available. Using device 0.")
            valid_devices = [0] if 0 in available else []

        return valid_devices

    def _get_primary_device(self) -> str:
        """Get primary device string."""
        if self.available_devices:
            return f"cuda:{self.available_devices[0]}"
        return "cpu"

    @property
    def device(self) -> str:
        """Get device string for single device usage."""
        return self.primary_device

    @property
    def device_map(self) -> Optional[Dict[int, int]]:
        """Get device map for model parallelism."""
        if not self.use_multi_gpu or len(self.available_devices) <= 1:
            return None

        # Simple balanced mapping
        device_map = {}
        for i, device_id in enumerate(self.available_devices):
            device_map[i] = device_id

        return device_map

    def get_memory_info(self) -> Dict[int, Dict[str, float]]:
        """Get memory information for all devices."""
        memory_info = {}

        for device_id in self.available_devices:
            with torch.cuda.device(device_id):
                total_memory = torch.cuda.get_device_properties(device_id).total_memory
                allocated_memory = torch.cuda.memory_allocated(device_id)
                cached_memory = torch.cuda.memory_reserved(device_id)
                free_memory = total_memory - cached_memory

                memory_info[device_id] = {
                    'total_gb': total_memory / 1e9,
                    'allocated_gb': allocated_memory / 1e9,
                    'cached_gb': cached_memory / 1e9,
                    'free_gb': free_memory / 1e9,
                    'utilization': allocated_memory / total_memory
                }

        return memory_info

    def print_memory_info(self):
        """Print memory information for all devices."""
        memory_info = self.get_memory_info()

        for device_id, info in memory_info.items():
            logger.info(f"GPU {device_id}:")
            logger.info(f"  Total: {info['total_gb']:.2f} GB")
            logger.info(f"  Allocated: {info['allocated_gb']:.2f} GB")
            logger.info(f"  Cached: {info['cached_gb']:.2f} GB")
            logger.info(f"  Free: {info['free_gb']:.2f} GB")
            logger.info(f"  Utilization: {info['utilization']:.1%}")

    def clear_cache(self):
        """Clear GPU cache for all devices."""
        for device_id in self.available_devices:
            with torch.cuda.device(device_id):
                torch.cuda.empty_cache()

        logger.info("GPU cache cleared for all devices")

    def set_device(self, device_id: int):
        """Set current CUDA device."""
        if device_id in self.available_devices:
            torch.cuda.set_device(device_id)
        else:
            logger.warning(f"Device {device_id} not available")

    @contextmanager
    def device_context(self, device_id: int):
        """Context manager for temporary device switching."""
        if device_id not in self.available_devices:
            logger.warning(f"Device {device_id} not available, using primary device")
            device_id = self.available_devices[0] if self.available_devices else 0

        original_device = torch.cuda.current_device()
        try:
            torch.cuda.set_device(device_id)
            yield
        finally:
            torch.cuda.set_device(original_device)

    def move_to_device(self, obj: torch.Tensor, device_id: Optional[int] = None) -> torch.Tensor:
        """Move tensor to specified device."""
        if device_id is None:
            device_id = self.available_devices[0] if self.available_devices else 0

        if device_id in self.available_devices:
            return obj.to(f"cuda:{device_id}")
        else:
            logger.warning(f"Device {device_id} not available, using primary device")
            return obj.to(self.primary_device)

    def get_optimal_batch_size(self, model_memory_gb: float, sequence_length: int = 512) -> int:
        """
        Estimate optimal batch size based on available memory.

        Args:
            model_memory_gb: Estimated model memory usage in GB
            sequence_length: Input sequence length

        Returns:
            Recommended batch size
        """
        if not self.available_devices:
            return 1

        memory_info = self.get_memory_info()
        min_free_memory = min(info['free_gb'] for info in memory_info.values())

        # Rough estimation: sequence_length * batch_size * 4 bytes per float32
        # Plus some buffer for activations and gradients
        memory_per_sample = sequence_length * 4e-9  # GB per sample
        safety_factor = 0.8  # Use 80% of available memory

        available_for_batch = (min_free_memory - model_memory_gb) * safety_factor
        estimated_batch_size = max(1, int(available_for_batch / memory_per_sample))

        logger.info(f"Estimated optimal batch size: {estimated_batch_size}")
        return estimated_batch_size

    def distribute_layers(self, num_layers: int) -> Dict[int, List[int]]:
        """
        Distribute layers across available devices.

        Args:
            num_layers: Total number of layers to distribute

        Returns:
            Dictionary mapping device_id to list of layer indices
        """
        if not self.use_multi_gpu or len(self.available_devices) <= 1:
            return {self.available_devices[0]: list(range(num_layers))}

        layers_per_device = num_layers // len(self.available_devices)
        remainder = num_layers % len(self.available_devices)

        distribution = {}
        layer_idx = 0

        for i, device_id in enumerate(self.available_devices):
            num_layers_this_device = layers_per_device + (1 if i < remainder else 0)
            distribution[device_id] = list(range(layer_idx, layer_idx + num_layers_this_device))
            layer_idx += num_layers_this_device

        logger.info(f"Layer distribution: {distribution}")
        return distribution


def setup_device_manager(device_ids: List[int] = None, use_multi_gpu: bool = False) -> DeviceManager:
    """
    Setup and return a DeviceManager instance.

    Args:
        device_ids: List of GPU device IDs to use
        use_multi_gpu: Whether to use multiple GPUs

    Returns:
        Configured DeviceManager instance
    """
    return DeviceManager(device_ids=device_ids, use_multi_gpu=use_multi_gpu)


def get_device_info() -> Dict[str, Union[int, List[Dict[str, Union[str, float]]]]]:
    """Get comprehensive device information."""
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'devices': []
    }

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            device_info = {
                'id': i,
                'name': props.name,
                'total_memory_gb': props.total_memory / 1e9,
                'major': props.major,
                'minor': props.minor,
                'multi_processor_count': props.multi_processor_count
            }
            info['devices'].append(device_info)

    return info