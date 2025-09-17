# SAE Analysis Toolkit

A modular toolkit for analyzing Sparse Autoencoders (SAE) in language models, focusing on entity knowledge representation and steering experiments.

## Features

- **Modular Design**: Each analysis step is separated into clear, independent modules
- **GPU Configuration**: Flexible multi-GPU support configuration
- **Visualization**: Scatter plot analysis of SAE feature activation frequencies
- **Steering Experiments**: Model behavior manipulation using SAE latents
- **Extensible**: Easy to adapt for different models and datasets

## Repository Structure

```
sae_analysis_toolkit/
├── config/
│   ├── __init__.py
│   ├── settings.py          # Global configuration
│   └── model_configs.py     # Model-specific configurations
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prompt_generator.py    # Generate prompts from entity data
│   │   ├── response_generator.py  # Generate model responses
│   │   └── classifier.py          # Classify known/unknown entities
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── sae_extractor.py       # Extract SAE activations
│   │   ├── score_calculator.py    # Calculate activation frequencies and scores
│   │   └── visualizer.py          # Create scatter plots
│   ├── steering/
│   │   ├── __init__.py
│   │   ├── latent_loader.py       # Load steering latents
│   │   └── steering_experiment.py # Run steering experiments
│   └── utils/
│       ├── __init__.py
│       ├── device_manager.py      # GPU device management
│       ├── model_loader.py        # Model loading utilities
│       └── file_utils.py          # File I/O utilities
├── scripts/
│   ├── run_analysis.py           # Main analysis pipeline
│   ├── run_steering.py           # Main steering pipeline
│   └── generate_plots.py         # Generate visualizations
├── data/
│   ├── input/                    # Input entity files
│   ├── prompts/                  # Generated prompts
│   ├── responses/                # Model responses
│   ├── classifications/          # Known/unknown classifications
│   ├── sae_activations/          # SAE activation data
│   └── results/                  # Final analysis results
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

1. Configure your setup in `config/settings.py`
2. Prepare your entity data in `data/input/`
3. Run the analysis pipeline:

```bash
python scripts/run_analysis.py --config config/settings.py --input data/input/entities.json
```

## Usage Examples

See the `scripts/` directory for example usage of each module.