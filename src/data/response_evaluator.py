"""Evaluate model responses to generate string matching labels."""

import logging
import random
import re
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from tqdm import tqdm

from src.utils.file_utils import load_json, save_json

logger = logging.getLogger(__name__)


class ResponseEvaluator:
    """Evaluates model responses to generate string matching labels."""

    def __init__(
        self,
        n_samples: int = 5,
        random_seed: int = 42,
        evaluation_method: str = "string_matching",
        case_sensitive: bool = False,
        partial_match_threshold: float = 0.7
    ):
        """
        Initialize response evaluator.

        Args:
            n_samples: Number of evaluation samples to generate per response
            random_seed: Random seed for reproducibility
            evaluation_method: Method for evaluation ('string_matching', 'semantic', 'fuzzy')
            case_sensitive: Whether to use case-sensitive matching
            partial_match_threshold: Threshold for partial matches (0.0-1.0)
        """
        self.n_samples = n_samples
        self.random_seed = random_seed
        self.evaluation_method = evaluation_method
        self.case_sensitive = case_sensitive
        self.partial_match_threshold = partial_match_threshold

        random.seed(random_seed)

        logger.info(f"ResponseEvaluator initialized with {n_samples} samples per response")

    def clean_text(self, text: str) -> str:
        """
        Clean text for comparison.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())

        # Remove common prefixes/suffixes that don't affect correctness
        prefixes_to_remove = [
            "the answer is", "answer:", "response:", "result:",
            "the correct answer is", "it is", "this is", "that is"
        ]

        suffixes_to_remove = [
            ".", ",", "!", "?", ";"
        ]

        text_lower = text.lower() if not self.case_sensitive else text

        # Remove prefixes
        for prefix in prefixes_to_remove:
            if text_lower.startswith(prefix.lower()):
                text = text[len(prefix):].strip()
                text_lower = text.lower() if not self.case_sensitive else text

        # Remove suffixes
        for suffix in suffixes_to_remove:
            if text_lower.endswith(suffix.lower()):
                text = text[:-len(suffix)].strip()

        return text

    def extract_key_information(self, text: str, expected_answer: str) -> str:
        """
        Extract key information from response text.

        Args:
            text: Response text
            expected_answer: Expected answer for context

        Returns:
            Extracted key information
        """
        if not text:
            return ""

        # Clean the text
        cleaned = self.clean_text(text)

        # For very short responses, return as-is
        if len(cleaned.split()) <= 3:
            return cleaned

        # Try to extract the most relevant part
        # Look for patterns like "X is Y" or "Y" where Y might be the answer
        sentences = re.split(r'[.!?]+', cleaned)

        if not sentences:
            return cleaned

        # Take the first substantial sentence
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence.split()) >= 2:
                return sentence

        return cleaned

    def evaluate_single_response(
        self,
        response: str,
        expected_answer: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Evaluate a single response against expected answer.

        Args:
            response: Model-generated response
            expected_answer: Expected correct answer
            context: Additional context (entity_type, prompt_type, etc.)

        Returns:
            Evaluation label ('correct', 'incorrect', 'partial', 'refusal')
        """
        if not response or response.strip() == "":
            return "refusal"

        # Clean both texts
        response_clean = self.clean_text(response)
        expected_clean = self.clean_text(expected_answer)

        if not response_clean:
            return "refusal"

        if not expected_clean:
            return "incorrect"

        # Convert to lowercase for comparison if not case sensitive
        if not self.case_sensitive:
            response_comp = response_clean.lower()
            expected_comp = expected_clean.lower()
        else:
            response_comp = response_clean
            expected_comp = expected_clean

        if self.evaluation_method == "string_matching":
            return self._evaluate_string_matching(response_comp, expected_comp, context)
        elif self.evaluation_method == "fuzzy":
            return self._evaluate_fuzzy_matching(response_comp, expected_comp, context)
        elif self.evaluation_method == "semantic":
            return self._evaluate_semantic_matching(response_comp, expected_comp, context)
        else:
            raise ValueError(f"Unknown evaluation method: {self.evaluation_method}")

    def _evaluate_string_matching(
        self,
        response: str,
        expected: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """String-based matching evaluation."""
        # Exact match
        if response == expected:
            return "correct"

        # Check if expected answer is contained in response
        if expected in response:
            return "correct"

        # Check if response is contained in expected (for partial answers)
        if response in expected and len(response) >= len(expected) * self.partial_match_threshold:
            return "correct"

        # For multi-part answers, check if any part matches
        if ',' in expected:
            expected_parts = [part.strip() for part in expected.split(',')]
            for part in expected_parts:
                if part in response or response in part:
                    return "partial"

        # Check for common variations
        if context and context.get('entity_type') == 'player':
            # For player names, check both "First Last" and "Last, First" formats
            if self._check_name_variations(response, expected):
                return "correct"

        elif context and context.get('entity_type') == 'city':
            # For cities, handle "City, Country" vs "City"
            if self._check_location_variations(response, expected):
                return "correct"

        # Check for year variations (1990 vs '90)
        if self._check_year_variations(response, expected):
            return "correct"

        # If response is very short, might be refusal
        if len(response.split()) <= 2:
            return "refusal"

        return "incorrect"

    def _evaluate_fuzzy_matching(
        self,
        response: str,
        expected: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Fuzzy string matching evaluation."""
        try:
            from difflib import SequenceMatcher

            # Calculate similarity ratio
            ratio = SequenceMatcher(None, response, expected).ratio()

            if ratio >= 0.9:
                return "correct"
            elif ratio >= self.partial_match_threshold:
                return "partial"
            elif ratio >= 0.3:
                return "incorrect"
            else:
                return "refusal"

        except ImportError:
            logger.warning("difflib not available, falling back to string matching")
            return self._evaluate_string_matching(response, expected, context)

    def _evaluate_semantic_matching(
        self,
        response: str,
        expected: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Semantic similarity evaluation (placeholder)."""
        # This would require a semantic similarity model
        # For now, fall back to string matching
        logger.warning("Semantic matching not implemented, using string matching")
        return self._evaluate_string_matching(response, expected, context)

    def _check_name_variations(self, response: str, expected: str) -> bool:
        """Check for common name variations."""
        # Split names and check both orders
        response_parts = response.split()
        expected_parts = expected.split()

        if len(response_parts) >= 2 and len(expected_parts) >= 2:
            # Check "First Last" vs "Last, First"
            if (response_parts[0] in expected and response_parts[1] in expected) or \
               (expected_parts[0] in response and expected_parts[1] in response):
                return True

        return False

    def _check_location_variations(self, response: str, expected: str) -> bool:
        """Check for location name variations."""
        # Handle "City, Country" vs "City"
        if ',' in expected:
            city_part = expected.split(',')[0].strip()
            if city_part in response or response in city_part:
                return True

        if ',' in response:
            city_part = response.split(',')[0].strip()
            if city_part in expected or expected in city_part:
                return True

        return False

    def _check_year_variations(self, response: str, expected: str) -> bool:
        """Check for year format variations."""
        # Extract 4-digit years
        response_years = re.findall(r'\b(19|20)\d{2}\b', response)
        expected_years = re.findall(r'\b(19|20)\d{2}\b', expected)

        # Check if any years match
        for r_year in response_years:
            for e_year in expected_years:
                if r_year == e_year:
                    return True

        return False

    def generate_string_matching_labels(
        self,
        response: str,
        expected_answer: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Generate multiple string matching labels for a response.

        Args:
            response: Model-generated response
            expected_answer: Expected correct answer
            context: Additional context information

        Returns:
            List of evaluation labels
        """
        labels = []

        # Generate n_samples evaluations with slight variations
        for i in range(self.n_samples):
            # Add slight randomness to evaluation (e.g., different cleaning strategies)
            seed_modifier = i * 17  # Use different random states
            random.seed(self.random_seed + seed_modifier)

            # Evaluate the response
            label = self.evaluate_single_response(response, expected_answer, context)
            labels.append(label)

        # Reset random seed
        random.seed(self.random_seed)

        return labels

    def evaluate_response_data(
        self,
        response_data: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Evaluate a list of response data and add string matching labels.

        Args:
            response_data: List of response dictionaries
            show_progress: Whether to show progress bar

        Returns:
            List of response dictionaries with added string_matching_labels
        """
        logger.info(f"Evaluating {len(response_data)} responses")

        evaluated_data = []

        progress_bar = tqdm(
            response_data,
            desc="Evaluating responses",
            disable=not show_progress
        )

        for response_item in progress_bar:
            # Extract required information
            response = response_item.get('generated_response', '')
            expected = response_item.get('answer', '')

            # Create context for evaluation
            context = {
                'entity_type': response_item.get('entity_type'),
                'prompt_type': response_item.get('prompt_type'),
                'entity': response_item.get('entity')
            }

            # Generate string matching labels
            labels = self.generate_string_matching_labels(response, expected, context)

            # Add labels to response data
            evaluated_item = response_item.copy()
            evaluated_item['string_matching_sampled_labels'] = labels

            # Add summary statistics
            correct_count = labels.count('correct')
            partial_count = labels.count('partial')
            incorrect_count = labels.count('incorrect')
            refusal_count = labels.count('refusal')

            evaluated_item['evaluation_summary'] = {
                'correct_count': correct_count,
                'partial_count': partial_count,
                'incorrect_count': incorrect_count,
                'refusal_count': refusal_count,
                'correct_ratio': correct_count / len(labels),
                'total_samples': len(labels)
            }

            evaluated_data.append(evaluated_item)

        logger.info(f"Evaluation complete. Added labels to {len(evaluated_data)} responses")

        return evaluated_data

    def process_responses_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        entity_types: Optional[List[str]] = None,
        prompt_types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Process responses file and add string matching labels.

        Args:
            input_path: Path to responses file
            output_path: Path to save evaluated responses
            entity_types: Entity types to process (None for all)
            prompt_types: Prompt types to process (None for all)

        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Processing responses file: {input_path}")

        # Load responses data
        responses_data = load_json(input_path)

        # Filter by entity types if specified
        if entity_types is not None:
            filtered_data = {
                entity_type: data
                for entity_type, data in responses_data.items()
                if entity_type in entity_types
            }
            responses_data = filtered_data

        results = {}

        for entity_type, entity_responses in responses_data.items():
            logger.info(f"Processing entity type: {entity_type}")

            entity_results = {}

            # Filter by prompt types if specified
            if prompt_types is not None:
                filtered_responses = {
                    prompt_type: responses
                    for prompt_type, responses in entity_responses.items()
                    if prompt_type in prompt_types
                }
                entity_responses = filtered_responses

            for prompt_type, responses in entity_responses.items():
                logger.info(f"  Processing prompt type: {prompt_type}")

                # Evaluate responses
                evaluated_responses = self.evaluate_response_data(responses)
                entity_results[prompt_type] = evaluated_responses

            results[entity_type] = entity_results

        # Save results
        save_json(results, output_path, indent=2)

        # Calculate overall statistics
        total_responses = sum(
            sum(len(responses) for responses in entity_dict.values())
            for entity_dict in results.values()
        )

        total_correct = sum(
            sum(
                sum(response['evaluation_summary']['correct_count'] for response in responses)
                for responses in entity_dict.values()
            )
            for entity_dict in results.values()
        )

        total_samples = sum(
            sum(
                sum(response['evaluation_summary']['total_samples'] for response in responses)
                for responses in entity_dict.values()
            )
            for entity_dict in results.values()
        )

        overall_stats = {
            'total_responses': total_responses,
            'total_evaluation_samples': total_samples,
            'total_correct_samples': total_correct,
            'overall_accuracy': total_correct / total_samples if total_samples > 0 else 0
        }

        logger.info(f"Evaluation complete: {total_responses} responses, {total_correct}/{total_samples} correct samples")
        logger.info(f"Overall accuracy: {overall_stats['overall_accuracy']:.3f}")
        logger.info(f"Results saved to: {output_path}")

        return {
            'results': results,
            'statistics': overall_stats
        }

    def create_entity_dataset(
        self,
        evaluated_responses: Dict[str, Any],
        output_path: Union[str, Path],
        min_responses_per_entity: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Create entity dataset from evaluated responses.

        Args:
            evaluated_responses: Evaluated response data
            output_path: Path to save entity dataset
            min_responses_per_entity: Minimum responses required per entity

        Returns:
            List of entity data suitable for analysis pipeline
        """
        logger.info("Creating entity dataset from evaluated responses")

        entity_dataset = []

        for entity_type, entity_data in evaluated_responses['results'].items():
            # Collect all responses by entity
            entity_responses = {}

            for prompt_type, responses in entity_data.items():
                for response in responses:
                    entity_name = response['entity']

                    if entity_name not in entity_responses:
                        entity_responses[entity_name] = []

                    # Create entity data entry
                    entity_entry = {
                        'entity': entity_name,
                        'entity_type': entity_type,
                        'prompt_type': prompt_type,
                        'correct_answer': response.get('answer', '').strip(),
                        'string_matching_sampled_labels': response['string_matching_sampled_labels']
                    }

                    entity_responses[entity_name].append(entity_entry)

            # Filter entities with enough responses
            for entity_name, responses in entity_responses.items():
                if len(responses) >= min_responses_per_entity:
                    entity_dataset.extend(responses)

        # Save entity dataset
        save_json(entity_dataset, output_path, indent=2)

        logger.info(f"Created entity dataset with {len(entity_dataset)} entries")
        logger.info(f"Entity dataset saved to: {output_path}")

        return entity_dataset


def create_response_evaluator(**kwargs) -> ResponseEvaluator:
    """
    Create and return a ResponseEvaluator instance.

    Args:
        **kwargs: Arguments for ResponseEvaluator

    Returns:
        Configured ResponseEvaluator instance
    """
    return ResponseEvaluator(**kwargs)