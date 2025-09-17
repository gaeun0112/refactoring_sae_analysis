# SAE Analysis Toolkit - Usage Guide

## Quick Start

1. **Install dependencies:**
```bash
cd sae_analysis_toolkit
pip install -r requirements.txt
```

2. **Run example usage:**
```bash
python scripts/example_usage.py
```

3. **Run full analysis pipeline:**
```bash
python scripts/run_analysis.py --input data/input/example_entities.json
```

## Step-by-Step Usage

### 1. Prepare Input Data

Create a JSON file with entity data in the following format:

```json
[
  {
    "entity": "Entity Name",
    "entity_type": "movie",
    "prompt_type": "movie_directors",
    "correct_answer": "Director Name"
  }
]
```

**Note:** You no longer need to provide `string_matching_sampled_labels` - these are automatically generated during the response evaluation step!

### 2. Configure Settings

Copy and modify the example configuration:

```bash
cp config/example_config.yaml config/my_config.yaml
```

Key settings to adjust:
- `device.device_ids`: GPU devices to use (e.g., `[0, 1]` for GPUs 0 and 1)
- `model.model_name`: Model to analyze (e.g., `"gemma-2-2b"`)
- `data.entity_types`: Entity types to process (e.g., `["player", "movie"]`)

### 3. Run Analysis Pipeline

**Full pipeline:**
```bash
python scripts/run_analysis.py --config config/my_config.yaml --input data/input/my_entities.json
```

**Individual steps:**
```bash
# Generate prompts only
python scripts/run_analysis.py --step prompts --input data/input/my_entities.json

# Run response evaluation only
python scripts/run_evaluation.py --responses data/responses/responses_model.json --output data/responses/evaluated_responses_model.json

# Run with specific entity types
python scripts/run_analysis.py --entity_types player movie --input data/input/my_entities.json
```

### 4. Run Steering Experiments

```bash
python scripts/run_steering.py --classifications data/classifications/classifications_model.json --prompts data/prompts/prompts_model.json
```

## Configuration Options

### GPU Configuration

**Single GPU:**
```yaml
device:
  device_ids: [0]
  use_multi_gpu: false
```

**Multi-GPU:**
```yaml
device:
  device_ids: [0, 1, 2, 3]
  use_multi_gpu: true
```

### Model Selection

**Gemma Models:**
```yaml
model:
  model_name: "gemma-2-2b"        # Base model
  # model_name: "gemma-2-2b-it"   # Instruction-tuned
  # model_name: "gemma-2-9b"      # Larger base model
```

**Llama Models:**
```yaml
model:
  model_name: "meta-llama/Llama-3.1-8B"
  use_chat_template: false  # Set to true for instruct models
```

### Analysis Configuration

**Entity Types:**
```yaml
data:
  entity_types: ["player", "song", "city", "movie"]
  min_correct_threshold: 3  # Minimum correct answers for "known" classification
```

**SAE Layers:**
```yaml
sae:
  layers: []        # Empty = all available layers
  # layers: [5, 10, 15]  # Specific layers only
```

## Pipeline Steps

The analysis pipeline now includes **7 main steps**:

1. **Prompt Generation** - Create prompts for entity queries
2. **Response Generation** - Generate model responses to prompts
3. **🆕 Response Evaluation** - Evaluate responses and generate string matching labels
4. **🆕 Entity Dataset Creation** - Create dataset with evaluation labels
5. **Entity Classification** - Classify entities as known/unknown based on labels
6. **SAE Feature Extraction** - Extract SAE features from model activations
7. **Visualization** - Create plots and analysis visualizations

## Output Files

The toolkit creates a structured output in the `data/` directory:

```
data/
├── prompts/
│   └── prompts_model.json                    # Generated prompts
├── responses/
│   ├── responses_model.json                  # Model responses
│   └── evaluated_responses_model.json        # 🆕 Evaluated responses with labels
├── input/
│   └── generated_entity_dataset_model.json   # 🆕 Entity dataset with evaluation labels
├── classifications/
│   ├── classifications_model.json            # Entity classifications
│   └── splits_classifications.json           # Train/test splits
├── sae_activations/
│   ├── sae_metadata.json                    # SAE extraction metadata
│   ├── sae_features_*.pt                    # SAE feature tensors
│   └── entity_data_*.json                   # Associated entity data
└── results/
    └── plots/
        ├── scatter_player.png               # Scatter plots by entity type
        ├── overview_summary.png             # Summary statistics
        └── *.html                           # Interactive plots
```

## Modular Usage

Each component can be used independently:

### Prompt Generation
```python
from src.data.prompt_generator import create_prompt_generator

generator = create_prompt_generator("gemma-2-2b", random_seed=42)
prompts = generator.generate_all_prompts(
    input_path="data/input/entities.json",
    output_path="data/prompts/prompts.json",
    entity_types=["player", "movie"],
    tokenizer=tokenizer
)
```

### Response Generation
```python
from src.data.response_generator import create_response_generator

response_gen = create_response_generator(model, tokenizer, device_manager)
responses = response_gen.process_prompt_file(
    input_path="data/prompts/prompts.json",
    output_path="data/responses/responses.json"
)
```

### 🆕 Response Evaluation
```python
from src.data.response_evaluator import create_response_evaluator

evaluator = create_response_evaluator(
    n_samples=5,
    random_seed=42,
    evaluation_method="string_matching"
)

# Evaluate responses and generate string matching labels
evaluation_results = evaluator.process_responses_file(
    input_path="data/responses/responses.json",
    output_path="data/responses/evaluated_responses.json",
    entity_types=["player", "movie"]
)

# Create entity dataset with evaluation labels
entity_dataset = evaluator.create_entity_dataset(
    evaluated_responses=evaluation_results,
    output_path="data/input/generated_entity_dataset.json"
)
```

### Entity Classification
```python
from src.data.classifier import create_entity_classifier

classifier = create_entity_classifier(min_correct_threshold=3)
classifications = classifier.process_responses_file(
    input_path="data/input/generated_entity_dataset.json",  # Use entity dataset with labels
    output_path="data/classifications/classifications.json"
)
```

### SAE Feature Extraction
```python
from src.analysis.sae_extractor import create_sae_extractor

extractor = create_sae_extractor("gemma-2-2b", device_manager)
features = extractor.process_classified_data(
    model=model,
    tokenizer=tokenizer,
    classifications_path="data/classifications/classifications.json",
    responses_path="data/responses/evaluated_responses.json",  # Use evaluated responses
    output_path="data/sae_activations/features.json"
)
```

### Visualization
```python
from src.analysis.visualizer import create_visualizer

visualizer = create_visualizer()
fig = visualizer.create_scatter_plot(
    feature_data={"known": [...], "unknown": [...]},
    entity_type="player",
    output_path="plots/scatter_player.png"
)
```

## Troubleshooting

### Memory Issues
- Reduce `batch_size` in configuration
- Use fewer layers for SAE analysis
- Enable gradient checkpointing for large models

### GPU Configuration
- Check available GPUs: `nvidia-smi`
- Verify CUDA installation: `torch.cuda.is_available()`
- Use `device_ids: []` to force CPU usage

### Model Loading
- Ensure HuggingFace token is set for gated models
- Check model name spelling in configuration
- Verify sufficient disk space for model downloads

### Dependencies
- Install SAE-lens: `pip install sae-lens`
- For visualization: `pip install plotly matplotlib`
- For YAML configs: `pip install pyyaml`

## Advanced Features

### 🆕 Response Evaluation Configuration
Customize the string matching evaluation process:

```python
evaluator = create_response_evaluator(
    n_samples=5,                      # Number of evaluation samples per response
    random_seed=42,                   # Random seed for reproducibility
    evaluation_method="string_matching",  # Evaluation method
    case_sensitive=False,             # Case-sensitive matching
    partial_match_threshold=0.7       # Threshold for partial matches (0-1)
)
```

**Evaluation Options:**
- `"string_matching"`: String-based matching with fuzzy logic
- `"fuzzy"`: Advanced fuzzy string matching (requires difflib)
- `"semantic"`: Semantic similarity evaluation (placeholder)

### 🆕 Standalone Response Evaluation
Run evaluation as a separate step:

```bash
# Basic evaluation
python scripts/run_evaluation.py \
    --responses data/responses/responses_model.json \
    --output data/responses/evaluated_responses_model.json

# With specific entity types
python scripts/run_evaluation.py \
    --responses data/responses/responses_model.json \
    --output data/responses/evaluated_responses_model.json \
    --entity_types player movie

# Custom configuration
python scripts/run_evaluation.py \
    --config config/my_config.yaml \
    --responses data/responses/responses_model.json \
    --output data/responses/evaluated_responses_model.json \
    --n_samples 10
```

### Custom SAE Analysis
Override default SAE configurations by specifying custom layers and scoring methods.

### Batch Processing
Process multiple entity files by running the pipeline with different input files.

### Integration with Existing Workflows
Use individual modules in Jupyter notebooks or custom scripts for research workflows.