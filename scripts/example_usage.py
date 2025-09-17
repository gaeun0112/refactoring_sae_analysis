#!/usr/bin/env python3
"""Example usage script demonstrating the SAE Analysis Toolkit."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config
from src.utils.device_manager import setup_device_manager
from src.utils.model_loader import create_model_loader
from src.data.prompt_generator import create_prompt_generator
from src.data.response_generator import create_response_generator
from src.data.classifier import create_entity_classifier
from src.analysis.visualizer import create_visualizer


def example_step_by_step():
    """Example of running the toolkit step by step."""
    print("=== SAE Analysis Toolkit Example ===\n")

    # Step 1: Setup configuration
    print("Step 1: Setting up configuration...")
    config = Config()
    config.model.model_name = "gemma-2-2b"
    config.data.entity_types = ["player", "movie"]
    config.model.batch_size = 8  # Smaller batch for demo
    print(f"Using model: {config.model.model_name}")
    print(f"Entity types: {config.data.entity_types}\n")

    # Step 2: Setup device manager
    print("Step 2: Setting up device manager...")
    device_manager = setup_device_manager(
        device_ids=[0],
        use_multi_gpu=False
    )
    print(f"Primary device: {device_manager.primary_device}\n")

    # Step 3: Load model (commented out to avoid actual loading)
    print("Step 3: Loading model and tokenizer...")
    print("# model_loader = create_model_loader(device_manager)")
    print("# model = model_loader.load_hooked_transformer(config.model.model_name)")
    print("# tokenizer = model.tokenizer")
    print("Model loading would happen here...\n")

    # Step 4: Generate prompts
    print("Step 4: Creating prompt generator...")
    prompt_generator = create_prompt_generator(
        config.model.model_name,
        config.data.random_seed
    )

    # Example of loading and processing entity data
    input_file = Path(__file__).parent.parent / "data/input/example_entities.json"
    print(f"Input file: {input_file}")

    if input_file.exists():
        entity_data = prompt_generator.load_entity_data(input_file)
        print(f"Loaded {len(entity_data)} entity queries")

        # Filter by entity types
        filtered_data = prompt_generator.filter_entities_by_type(
            entity_data, config.data.entity_types
        )
        print(f"Filtered to {len(filtered_data)} queries for specified entity types")
    else:
        print("Example entity data file not found")

    print()

    # Step 5: Response generation (placeholder)
    print("Step 5: Response generation...")
    print("# response_generator = create_response_generator(model, tokenizer, device_manager)")
    print("# responses = response_generator.generate_responses_for_prompt_data(prompt_data)")
    print("Response generation would happen here...\n")

    # Step 6: Entity classification
    print("Step 6: Creating entity classifier...")
    classifier = create_entity_classifier(
        min_correct_threshold=config.data.min_correct_threshold,
        test_split_ratio=config.data.test_split_ratio,
        random_seed=config.data.random_seed
    )
    print(f"Classifier threshold: {config.data.min_correct_threshold}")
    print("Entity classification would process response quality here...\n")

    # Step 7: SAE extraction (placeholder)
    print("Step 7: SAE feature extraction...")
    print("# sae_extractor = create_sae_extractor(config.model.model_name, device_manager)")
    print("# sae_features = sae_extractor.extract_sae_features(activations, layers)")
    print("SAE feature extraction would happen here...\n")

    # Step 8: Visualization
    print("Step 8: Creating visualizer...")
    visualizer = create_visualizer(
        color_scheme=config.visualization.color_scheme,
        figure_size=config.visualization.figure_size,
        dpi=config.visualization.dpi
    )
    print(f"Visualizer colors: {config.visualization.color_scheme}")
    print("Visualization would create scatter plots here...\n")

    print("=== Example Complete ===")
    print("This demonstrates the modular structure of the toolkit.")
    print("Each step can be run independently with intermediate results saved.")


def example_file_operations():
    """Example of file operations and data flow."""
    print("\n=== File Operations Example ===\n")

    # Show expected data flow
    print("Data Flow:")
    print("1. Input: data/input/example_entities.json")
    print("   └─> Entity data with attributes and quality labels")
    print()
    print("2. Prompts: data/prompts/prompts_model.json")
    print("   └─> Generated prompts for each entity and relation")
    print()
    print("3. Responses: data/responses/responses_model.json")
    print("   └─> Model-generated responses to prompts")
    print()
    print("4. Classifications: data/classifications/classifications_model.json")
    print("   └─> Known/unknown entity classifications with train/test splits")
    print()
    print("5. SAE Features: data/sae_activations/sae_features_model.json")
    print("   └─> Extracted SAE feature activations")
    print()
    print("6. Results: data/results/plots/")
    print("   └─> Scatter plots and analysis visualizations")


def main():
    """Main function."""
    print("SAE Analysis Toolkit - Example Usage\n")

    # Run examples
    example_step_by_step()
    example_file_operations()

    # Show configuration options
    print("\n=== Configuration Options ===")
    print("GPU Configuration:")
    print("  - Single GPU: device_ids=[0]")
    print("  - Multi-GPU: device_ids=[0,1,2,3], use_multi_gpu=True")
    print()
    print("Model Options:")
    print("  - Gemma: gemma-2-2b, gemma-2-9b, gemma-2-2b-it")
    print("  - Llama: meta-llama/Llama-3.1-8B")
    print()
    print("Analysis Options:")
    print("  - Entity types: player, song, city, movie")
    print("  - Scoring methods: absolute_difference, relative_difference, t_test")
    print("  - Layers: specify list or use all available")

    print("\nFor full pipeline execution:")
    print("python scripts/run_analysis.py --input data/input/example_entities.json")


if __name__ == '__main__':
    main()