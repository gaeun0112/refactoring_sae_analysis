#!/usr/bin/env python3
"""Main script for running SAE analysis pipeline."""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config, load_config_from_file, load_tokens_from_file
from src.utils.device_manager import setup_device_manager
from src.utils.model_loader import create_model_loader
from src.utils.file_utils import FileManager
from src.data.prompt_generator import create_prompt_generator
from src.data.response_generator import create_response_generator
from src.data.response_evaluator import create_response_evaluator
from src.data.classifier import create_entity_classifier
from src.analysis.sae_extractor import create_sae_extractor
from src.analysis.visualizer import create_visualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_analysis_pipeline(config: Config):
    """Setup all components for analysis pipeline."""
    logger.info("Setting up analysis pipeline...")

    # Setup device manager
    device_manager = setup_device_manager(
        device_ids=config.device.device_ids,
        use_multi_gpu=config.device.use_multi_gpu
    )

    # Setup model loader
    model_loader = create_model_loader(device_manager)

    # Setup file manager
    file_manager = FileManager(config.paths.base_path)

    # Setup other components
    prompt_generator = create_prompt_generator(
        config.model.model_name,
        config.data.random_seed
    )

    response_evaluator = create_response_evaluator(
        n_samples=5,
        random_seed=config.data.random_seed,
        evaluation_method="string_matching"
    )

    entity_classifier = create_entity_classifier(
        min_correct_threshold=config.data.min_correct_threshold,
        test_split_ratio=config.data.test_split_ratio,
        random_seed=config.data.random_seed
    )

    sae_extractor = create_sae_extractor(
        config.model.model_name,
        device_manager,
        sae_width=config.sae.sae_width,
        batch_size=config.model.batch_size
    )

    visualizer = create_visualizer(
        color_scheme=config.visualization.color_scheme,
        figure_size=config.visualization.figure_size,
        dpi=config.visualization.dpi
    )

    return {
        'device_manager': device_manager,
        'model_loader': model_loader,
        'file_manager': file_manager,
        'prompt_generator': prompt_generator,
        'response_evaluator': response_evaluator,
        'entity_classifier': entity_classifier,
        'sae_extractor': sae_extractor,
        'visualizer': visualizer
    }


def run_full_pipeline(config: Config, input_file: str):
    """Run the complete SAE analysis pipeline."""
    logger.info("Starting full SAE analysis pipeline")

    # Setup components
    components = setup_analysis_pipeline(config)

    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    model = components['model_loader'].load_hooked_transformer(
        config.model.model_name,
        torch_dtype=config.model.torch_dtype_obj
    )
    tokenizer = model.tokenizer

    # Create response generator
    response_generator = create_response_generator(
        model, tokenizer, components['device_manager'],
        max_new_tokens=config.steering.max_new_tokens,
        batch_size=config.model.batch_size
    )

    # Step 1: Generate prompts
    logger.info("Step 1: Generating prompts...")
    prompts_path = config.paths.prompts_path / f"prompts_{config.model.model_name.replace('/', '_')}.json"

    prompt_results = components['prompt_generator'].generate_all_prompts(
        input_path=input_file,
        output_path=prompts_path,
        entity_types=config.data.entity_types,
        tokenizer=tokenizer,
        include_chat=config.model.use_chat_template,
        include_steering=True
    )

    # Step 2: Generate responses
    logger.info("Step 2: Generating model responses...")
    responses_path = config.paths.responses_path / f"responses_{config.model.model_name.replace('/', '_')}.json"

    response_results = response_generator.process_prompt_file(
        input_path=prompts_path,
        output_path=responses_path,
        entity_types=config.data.entity_types,
        prompt_types=['base'],  # Focus on base prompts for analysis
        use_formatted=config.model.use_chat_template
    )

    # Step 3: Evaluate responses and generate string matching labels
    logger.info("Step 3: Evaluating responses and generating string matching labels...")
    evaluated_responses_path = config.paths.responses_path / f"evaluated_responses_{config.model.model_name.replace('/', '_')}.json"

    evaluation_results = components['response_evaluator'].process_responses_file(
        input_path=responses_path,
        output_path=evaluated_responses_path,
        entity_types=config.data.entity_types
    )

    # Step 4: Create entity dataset with string matching labels
    logger.info("Step 4: Creating entity dataset...")
    entity_dataset_path = config.paths.input_path / f"generated_entity_dataset_{config.model.model_name.replace('/', '_')}.json"

    entity_dataset = components['response_evaluator'].create_entity_dataset(
        evaluated_responses=evaluation_results,
        output_path=entity_dataset_path
    )

    # Step 5: Classify entities as known/unknown based on string matching labels
    logger.info("Step 5: Classifying entities as known/unknown...")
    classifications_path = config.paths.classifications_path / f"classifications_{config.model.model_name.replace('/', '_')}.json"

    classification_results = components['entity_classifier'].process_responses_file(
        input_path=entity_dataset_path,
        output_path=classifications_path,
        entity_types=config.data.entity_types
    )

    # Step 6: Extract SAE features
    logger.info("Step 6: Extracting SAE features...")
    sae_path = config.paths.sae_activations_path / f"sae_features_{config.model.model_name.replace('/', '_')}.json"

    sae_results = components['sae_extractor'].process_classified_data(
        model=model,
        tokenizer=tokenizer,
        classifications_path=classifications_path,
        responses_path=evaluated_responses_path,  # Use evaluated responses
        output_path=sae_path,
        entity_types=config.data.entity_types,
        layers=config.sae.layers if config.sae.layers else None,
        use_formatted_prompt=config.model.use_chat_template
    )

    # Step 7: Create visualizations
    logger.info("Step 7: Creating visualizations...")
    plots_path = config.paths.plots_path / config.model.model_name.replace('/', '_')

    # This would require processed feature data - placeholder for now
    logger.info("Visualization step would require processed feature analysis")

    logger.info("Full pipeline completed successfully!")

    return {
        'prompts': prompt_results,
        'responses': response_results,
        'evaluations': evaluation_results,
        'entity_dataset': entity_dataset,
        'classifications': classification_results,
        'sae_features': sae_results
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Run SAE Analysis Pipeline')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--input', type=str, required=True, help='Path to input entity file')
    parser.add_argument('--model', type=str, help='Model name override')
    parser.add_argument('--entity_types', nargs='+', help='Entity types to process')
    parser.add_argument('--step', type=str, choices=['prompts', 'responses', 'classify', 'sae', 'visualize', 'all'],
                       default='all', help='Pipeline step to run')

    args = parser.parse_args()

    # Load tokens first
    load_tokens_from_file()

    # Load configuration
    if args.config:
        config = load_config_from_file(args.config)
    else:
        config = Config()

    # Apply command line overrides
    if args.model:
        config.model.model_name = args.model
    if args.entity_types:
        config.data.entity_types = args.entity_types

    # Validate input file
    input_file = Path(args.input)
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return 1

    try:
        if args.step == 'all':
            results = run_full_pipeline(config, input_file)
            logger.info("Pipeline completed successfully")
        else:
            logger.info(f"Running single step: {args.step}")
            # Individual step execution would be implemented here
            logger.info("Individual step execution not implemented yet")

        return 0

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())