#!/usr/bin/env python3
"""Script for running response evaluation step only."""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config, load_config_from_file, load_tokens_from_file
from src.data.response_evaluator import create_response_evaluator
from src.utils.file_utils import load_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_response_evaluation(
    responses_file: str,
    output_file: str,
    config: Config
):
    """Run response evaluation step."""
    logger.info("Starting response evaluation")

    # Create response evaluator
    evaluator = create_response_evaluator(
        n_samples=5,
        random_seed=config.data.random_seed,
        evaluation_method="string_matching",
        case_sensitive=False,
        partial_match_threshold=0.7
    )

    # Process responses
    evaluation_results = evaluator.process_responses_file(
        input_path=responses_file,
        output_path=output_file,
        entity_types=config.data.entity_types
    )

    # Create entity dataset
    entity_dataset_path = Path(output_file).parent / f"entity_dataset_{Path(output_file).stem}.json"
    entity_dataset = evaluator.create_entity_dataset(
        evaluated_responses=evaluation_results,
        output_path=entity_dataset_path
    )

    logger.info(f"Response evaluation completed successfully!")
    logger.info(f"Evaluated responses saved to: {output_file}")
    logger.info(f"Entity dataset saved to: {entity_dataset_path}")

    return {
        'evaluation_results': evaluation_results,
        'entity_dataset_path': entity_dataset_path,
        'entity_dataset': entity_dataset
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Run Response Evaluation')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--responses', type=str, required=True, help='Path to responses file')
    parser.add_argument('--output', type=str, required=True, help='Path to save evaluation results')
    parser.add_argument('--entity_types', nargs='+', help='Entity types to process')
    parser.add_argument('--n_samples', type=int, default=5, help='Number of evaluation samples per response')

    args = parser.parse_args()

    # Load tokens first
    load_tokens_from_file()

    # Load configuration
    if args.config:
        config = load_config_from_file(args.config)
    else:
        config = Config()

    # Apply overrides
    if args.entity_types:
        config.data.entity_types = args.entity_types

    # Validate input file
    if not Path(args.responses).exists():
        logger.error(f"Responses file not found: {args.responses}")
        return 1

    try:
        results = run_response_evaluation(args.responses, args.output, config)
        logger.info("Response evaluation completed successfully")

        # Print summary statistics
        stats = results['evaluation_results']['statistics']
        logger.info(f"Summary statistics:")
        logger.info(f"  Total responses: {stats['total_responses']}")
        logger.info(f"  Total evaluation samples: {stats['total_evaluation_samples']}")
        logger.info(f"  Overall accuracy: {stats['overall_accuracy']:.3f}")

        return 0

    except Exception as e:
        logger.error(f"Response evaluation failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())