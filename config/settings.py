"""Global configuration settings for SAE Analysis Toolkit."""

import torch
import os
from typing import List, Dict, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DeviceConfig:
    """Device configuration for GPU usage."""
    device_ids: List[int] = field(default_factory=lambda: [0])  # GPU device IDs to use
    use_multi_gpu: bool = False  # Whether to use multiple GPUs
    device_map: Optional[str] = None  # Device mapping strategy ('auto', 'balanced', etc.)
    max_memory: Optional[Dict[int, str]] = None  # Memory limits per device

    @property
    def primary_device(self) -> str:
        """Get primary device string."""
        if torch.cuda.is_available() and self.device_ids:
            return f"cuda:{self.device_ids[0]}"
        return "cpu"

    @property
    def device_str(self) -> str:
        """Get device string for multi-GPU setup."""
        if self.use_multi_gpu and len(self.device_ids) > 1:
            return f"cuda:{','.join(map(str, self.device_ids))}"
        return self.primary_device


@dataclass
class ModelConfig:
    """Model configuration settings."""
    model_name: str = "gemma-2-2b"
    model_path: Optional[str] = None
    use_chat_template: bool = False
    max_length: int = 512
    batch_size: int = 16
    torch_dtype: str = "float16"  # 'float16', 'bfloat16', 'float32'

    @property
    def torch_dtype_obj(self):
        """Get torch dtype object."""
        dtype_map = {
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
            'float32': torch.float32
        }
        return dtype_map.get(self.torch_dtype, torch.float16)


@dataclass
class SAEConfig:
    """SAE configuration settings."""
    sae_repo_id: str = "google/gemma-scope-2b-pt-res"
    sae_width: str = "16k"
    layers: List[int] = field(default_factory=list)  # If empty, will use all available layers


@dataclass
class DataConfig:
    """Data processing configuration."""
    entity_types: List[str] = field(default_factory=lambda: ['player', 'song', 'city', 'movie'])
    min_correct_threshold: int = 3  # Minimum correct answers to classify as 'known'
    test_split_ratio: float = 0.5
    validation_split_ratio: float = 0.1
    random_seed: int = 42


@dataclass
class AnalysisConfig:
    """Analysis configuration settings."""
    scoring_method: str = "absolute_difference"  # 'absolute_difference', 'relative_difference', 't_test'
    min_activations: Optional[List[float]] = None
    eps: float = 1e-6
    top_k_features: int = 10


@dataclass
class SteeringConfig:
    """Steering experiment configuration."""
    max_new_tokens: int = 30
    coeff_values: Dict[str, Union[int, float]] = field(
        default_factory=lambda: {'known': 15, 'unknown': 20}
    )
    pos_type: str = "entity_last"  # 'all', 'entity', 'entity_last', etc.
    n_samples: int = 100


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    figure_size: tuple = (10, 8)
    dpi: int = 300
    save_format: str = "png"  # 'png', 'pdf', 'svg'
    color_scheme: Dict[str, str] = field(default_factory=lambda: {
        'known': '#82B366',
        'unknown': '#FF9999',
        'background': 'grey'
    })


@dataclass
class PathConfig:
    """Path configuration for data and outputs."""
    base_path: Path = Path(".")
    data_path: Path = Path("data")
    input_path: Path = Path("data/input")
    prompts_path: Path = Path("data/prompts")
    responses_path: Path = Path("data/responses")
    classifications_path: Path = Path("data/classifications")
    sae_activations_path: Path = Path("data/sae_activations")
    results_path: Path = Path("data/results")
    plots_path: Path = Path("data/results/plots")

    def __post_init__(self):
        """Ensure all paths are relative to base_path."""
        for attr_name in dir(self):
            if attr_name.endswith('_path') and attr_name != 'base_path':
                attr_value = getattr(self, attr_name)
                if isinstance(attr_value, Path):
                    setattr(self, attr_name, self.base_path / attr_value)


@dataclass
class Config:
    """Main configuration class combining all settings."""
    device: DeviceConfig = field(default_factory=DeviceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    data: DataConfig = field(default_factory=DataConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self):
        """Post-initialization setup."""
        # Create directories if they don't exist
        for attr_name in dir(self.paths):
            if attr_name.endswith('_path'):
                path = getattr(self.paths, attr_name)
                if isinstance(path, Path):
                    path.mkdir(parents=True, exist_ok=True)


# Default configuration instance
default_config = Config()


def load_tokens_from_file(tokens_path: str = "config/tokens.yaml") -> Dict[str, Dict[str, str]]:
    """Load tokens from YAML file."""
    import yaml

    tokens_path = Path(tokens_path)

    if not tokens_path.exists():
        print(f"⚠️  Tokens file not found: {tokens_path}")
        print(f"📋 Create {tokens_path} from {tokens_path}.template and add your tokens")
        return {}

    try:
        with open(tokens_path, 'r') as f:
            tokens = yaml.safe_load(f) or {}

        # Set environment variables for HuggingFace
        if 'huggingface' in tokens and 'token' in tokens['huggingface']:
            hf_token = tokens['huggingface']['token']
            if hf_token and hf_token != "YOUR_HUGGINGFACE_TOKEN_HERE":
                os.environ['HUGGINGFACE_HUB_TOKEN'] = hf_token
                os.environ['HF_TOKEN'] = hf_token  # Alternative env var
                print("✅ HuggingFace token loaded")

        # Set other environment variables
        if 'openai' in tokens and 'api_key' in tokens['openai']:
            openai_key = tokens['openai']['api_key']
            if openai_key and openai_key != "YOUR_OPENAI_API_KEY_HERE":
                os.environ['OPENAI_API_KEY'] = openai_key
                print("✅ OpenAI API key loaded")

        if 'wandb' in tokens and 'api_key' in tokens['wandb']:
            wandb_key = tokens['wandb']['api_key']
            if wandb_key and wandb_key != "YOUR_WANDB_API_KEY_HERE":
                os.environ['WANDB_API_KEY'] = wandb_key
                print("✅ Weights & Biases API key loaded")

        return tokens

    except Exception as e:
        print(f"❌ Error loading tokens: {e}")
        return {}


def load_config_from_file(config_path: str) -> Config:
    """Load configuration from YAML or JSON file."""
    import json
    import yaml

    config_path = Path(config_path)

    if config_path.suffix.lower() == '.json':
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
    elif config_path.suffix.lower() in ['.yaml', '.yml']:
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")

    # Create config object from dictionary with proper nested dataclass handling
    config = Config()

    # Handle nested configuration sections
    if 'device' in config_dict:
        config.device = DeviceConfig(**config_dict['device'])
    if 'model' in config_dict:
        config.model = ModelConfig(**config_dict['model'])
    if 'sae' in config_dict:
        config.sae = SAEConfig(**config_dict['sae'])
    if 'data' in config_dict:
        config.data = DataConfig(**config_dict['data'])
    if 'analysis' in config_dict:
        config.analysis = AnalysisConfig(**config_dict['analysis'])
    if 'steering' in config_dict:
        config.steering = SteeringConfig(**config_dict['steering'])
    if 'visualization' in config_dict:
        config.visualization = VisualizationConfig(**config_dict['visualization'])
    if 'paths' in config_dict:
        # Convert path strings to Path objects
        path_dict = config_dict['paths'].copy()
        for key, value in path_dict.items():
            if isinstance(value, str):
                path_dict[key] = Path(value)
        config.paths = PathConfig(**path_dict)

    # Trigger post-init processing
    config.__post_init__()

    return config


def save_config_to_file(config: Config, config_path: str):
    """Save configuration to YAML or JSON file."""
    import json
    import yaml
    from dataclasses import asdict

    config_path = Path(config_path)
    config_dict = asdict(config)

    if config_path.suffix.lower() == '.json':
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
    elif config_path.suffix.lower() in ['.yaml', '.yml']:
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, indent=2, default_flow_style=False)
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")