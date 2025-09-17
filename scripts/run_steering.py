#!/usr/bin/env python3
"""Main script for running steering experiments."""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config, load_config_from_file
from src.utils.device_manager import setup_device_manager
from src.utils.model_loader import create_model_loader
from src.utils.file_utils import load_json, save_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_steering_experiment(config: Config, classifications_file: str, prompts_file: str):
    """Run steering experiment using classified entities."""
    logger.info("Starting steering experiment")

    # Setup device manager
    device_manager = setup_device_manager(
        device_ids=config.device.device_ids,
        use_multi_gpu=config.device.use_multi_gpu
    )

    # Load model
    model_loader = create_model_loader(device_manager)
    model = model_loader.load_hooked_transformer(
        config.model.model_name,
        torch_dtype=config.model.torch_dtype_obj
    )

    # Load data
    classifications = load_json(classifications_file)
    prompts_data = load_json(prompts_file)

    # Extract steering prompts for entities
    steering_results = {}

    for entity_type in config.data.entity_types:
        if entity_type not in classifications:
            continue

        logger.info(f"Processing entity type: {entity_type}")

        # Get known and unknown entities
        splits = classifications[entity_type]['splits']
        known_entities = splits['known']['test']
        unknown_entities = splits['unknown']['test']

        # Get steering prompts
        if 'steering' in prompts_data.get(entity_type, {}):
            steering_prompts = prompts_data[entity_type]['steering']

            # Filter prompts by entity classification
            known_prompts = [p for p in steering_prompts if p['entity'] in known_entities]
            unknown_prompts = [p for p in steering_prompts if p['entity'] in unknown_entities]

            # Run steering experiments
            # This is a placeholder - actual steering implementation would go here
            logger.info(f"Would run steering on {len(known_prompts)} known and {len(unknown_prompts)} unknown entities")

            steering_results[entity_type] = {
                'known_prompts': len(known_prompts),
                'unknown_prompts': len(unknown_prompts),
                'total_prompts': len(known_prompts) + len(unknown_prompts)
            }

    # Save results
    output_path = config.paths.results_path / f"steering_results_{config.model.model_name.replace('/', '_')}.json"
    save_json(steering_results, output_path)

    logger.info(f"Steering experiment completed. Results saved to: {output_path}")
    return steering_results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Run Steering Experiments')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--classifications', type=str, required=True, help='Path to classifications file')
    parser.add_argument('--prompts', type=str, required=True, help='Path to prompts file')
    parser.add_argument('--model', type=str, help='Model name override')

    args = parser.parse_args()

    # Load configuration
    if args.config:
        config = load_config_from_file(args.config)
    else:
        config = Config()

    # Apply overrides
    if args.model:
        config.model.model_name = args.model

    # Validate files
    for file_path in [args.classifications, args.prompts]:
        if not Path(file_path).exists():
            logger.error(f"File not found: {file_path}")
            return 1

    try:
        results = run_steering_experiment(config, args.classifications, args.prompts)
        logger.info("Steering experiment completed successfully")
        return 0

    except Exception as e:
        logger.error(f"Steering experiment failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())