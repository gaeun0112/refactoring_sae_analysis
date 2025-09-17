"""Classify entities as known or unknown based on model responses."""

import logging
import random
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import defaultdict

from src.utils.file_utils import load_json, save_json

logger = logging.getLogger(__name__)


class EntityClassifier:
    """Classifies entities as known or unknown based on response quality."""

    def __init__(
        self,
        min_correct_threshold: int = 3,
        test_split_ratio: float = 0.5,
        validation_split_ratio: float = 0.1,
        random_seed: int = 42,
        consider_refusal_label: bool = False
    ):
        """
        Initialize entity classifier.

        Args:
            min_correct_threshold: Minimum correct responses to classify as 'known'
            test_split_ratio: Ratio for test split
            validation_split_ratio: Ratio for validation split (from test)
            random_seed: Random seed for reproducibility
            consider_refusal_label: Whether to consider refusal labels
        """
        self.min_correct_threshold = min_correct_threshold
        self.test_split_ratio = test_split_ratio
        self.validation_split_ratio = validation_split_ratio
        self.random_seed = random_seed
        self.consider_refusal_label = consider_refusal_label

        random.seed(random_seed)

        logger.info(f"EntityClassifier initialized with threshold={min_correct_threshold}")

    def evaluate_response_quality(
        self,
        response: str,
        expected_answer: str,
        method: str = "string_matching"
    ) -> str:
        """
        Evaluate the quality of a model response.

        Args:
            response: Generated model response
            expected_answer: Expected correct answer
            method: Evaluation method ('string_matching', 'semantic', etc.)

        Returns:
            Quality label ('correct', 'incorrect', 'partial', 'refusal')
        """
        if not response or response.strip() == '':
            return 'refusal'

        response_clean = response.strip().lower()
        expected_clean = expected_answer.strip().lower()

        if method == "string_matching":
            # Simple string matching approach
            if expected_clean in response_clean:
                return 'correct'
            elif len(response_clean) < 5:  # Very short responses might be refusals
                return 'refusal'
            else:
                return 'incorrect'

        elif method == "semantic":
            # Placeholder for semantic similarity evaluation
            # In practice, you might use sentence transformers or other models
            similarity_score = self._compute_semantic_similarity(response_clean, expected_clean)
            if similarity_score > 0.8:
                return 'correct'
            elif similarity_score > 0.5:
                return 'partial'
            else:
                return 'incorrect'

        else:
            raise ValueError(f"Unknown evaluation method: {method}")

    def _compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute semantic similarity between two texts.
        This is a placeholder - implement with actual similarity models.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score between 0 and 1
        """
        # Simple word overlap for demonstration
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union)

    def classify_entity_responses(
        self,
        entity_responses: List[Dict[str, Any]],
        evaluation_method: str = "string_matching"
    ) -> Dict[str, Any]:
        """
        Classify responses for a single entity.

        Args:
            entity_responses: List of response dictionaries for one entity
            evaluation_method: Method for evaluating response quality

        Returns:
            Dictionary with entity classification information
        """
        entity_name = entity_responses[0]['entity']
        entity_type = entity_responses[0]['entity_type']

        quality_labels = []
        evaluations = []

        for response_data in entity_responses:
            response = response_data.get('generated_response', '')
            expected = response_data.get('answer', '')

            quality = self.evaluate_response_quality(
                response, expected, evaluation_method
            )
            quality_labels.append(quality)

            evaluations.append({
                'prompt_type': response_data.get('prompt_type', ''),
                'response': response,
                'expected': expected,
                'quality': quality
            })

        # Count quality labels
        correct_count = quality_labels.count('correct')
        incorrect_count = quality_labels.count('incorrect')
        partial_count = quality_labels.count('partial')
        refusal_count = quality_labels.count('refusal')

        # Determine entity classification
        if self.consider_refusal_label and refusal_count > 0:
            classification = 'refusal'
        elif correct_count > self.min_correct_threshold:
            classification = 'known'
        elif correct_count == 0:
            classification = 'unknown'
        else:
            classification = 'ambiguous'  # Some correct but not enough

        return {
            'entity': entity_name,
            'entity_type': entity_type,
            'classification': classification,
            'statistics': {
                'total_responses': len(entity_responses),
                'correct_count': correct_count,
                'incorrect_count': incorrect_count,
                'partial_count': partial_count,
                'refusal_count': refusal_count,
                'correct_ratio': correct_count / len(entity_responses)
            },
            'evaluations': evaluations
        }

    def classify_entities_by_type(
        self,
        responses_data: Dict[str, List[Dict[str, Any]]],
        evaluation_method: str = "string_matching"
    ) -> Dict[str, Dict[str, Any]]:
        """
        Classify all entities for a specific entity type.

        Args:
            responses_data: Dictionary with prompt_type -> response_data mapping
            evaluation_method: Method for evaluating response quality

        Returns:
            Dictionary with entity classifications
        """
        # Group responses by entity
        entity_responses = defaultdict(list)

        for prompt_type, responses in responses_data.items():
            for response_data in responses:
                entity_name = response_data['entity']
                entity_responses[entity_name].append(response_data)

        # Classify each entity
        classifications = {}

        for entity_name, responses in entity_responses.items():
            classification_result = self.classify_entity_responses(
                responses, evaluation_method
            )
            classifications[entity_name] = classification_result

        logger.info(f"Classified {len(classifications)} entities")

        return classifications

    def create_train_test_splits(
        self,
        classifications: Dict[str, Dict[str, Any]],
        return_type: str = 'entity'
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        Create train/test splits for known and unknown entities.

        Args:
            classifications: Entity classification results
            return_type: 'entity' or 'prompt' - what to return in splits

        Returns:
            Dictionary with train/test splits for known/unknown
        """
        # Separate entities by classification
        known_entities = []
        unknown_entities = []

        for entity_name, result in classifications.items():
            if result['classification'] == 'known':
                known_entities.append(entity_name)
            elif result['classification'] == 'unknown':
                unknown_entities.append(entity_name)

        # Create splits
        splits = {
            'known': {},
            'unknown': {}
        }

        for label, entities in [('known', known_entities), ('unknown', unknown_entities)]:
            if len(entities) == 0:
                logger.warning(f"No {label} entities found for splitting")
                splits[label] = {
                    'train': [],
                    'validation': [],
                    'test': []
                }
                continue

            # Train/test split
            train_entities, test_entities = train_test_split(
                entities,
                test_size=self.test_split_ratio,
                random_state=self.random_seed
            )

            # Validation split from test
            if len(test_entities) > 1:
                val_entities, final_test_entities = train_test_split(
                    test_entities,
                    test_size=1 - self.validation_split_ratio,
                    random_state=self.random_seed
                )
            else:
                val_entities = []
                final_test_entities = test_entities

            splits[label] = {
                'train': train_entities,
                'validation': val_entities,
                'test': final_test_entities
            }

        # Log split statistics
        for label in ['known', 'unknown']:
            total = len(known_entities if label == 'known' else unknown_entities)
            train_size = len(splits[label]['train'])
            val_size = len(splits[label]['validation'])
            test_size = len(splits[label]['test'])

            logger.info(
                f"{label.capitalize()} entities - Total: {total}, "
                f"Train: {train_size}, Val: {val_size}, Test: {test_size}"
            )

        return splits

    def get_entity_prompts_by_split(
        self,
        responses_data: Dict[str, List[Dict[str, Any]]],
        splits: Dict[str, Dict[str, List[str]]],
        split_name: str = 'train',
        prompt_types: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get prompts for entities in a specific split.

        Args:
            responses_data: Response data by prompt type
            splits: Train/test splits
            split_name: Split to extract ('train', 'test', 'validation')
            prompt_types: Specific prompt types to include

        Returns:
            Dictionary with known/unknown prompt data
        """
        result = {'known': [], 'unknown': []}

        for label in ['known', 'unknown']:
            entities_in_split = splits[label][split_name]

            for prompt_type, responses in responses_data.items():
                if prompt_types is not None and prompt_type not in prompt_types:
                    continue

                for response_data in responses:
                    if response_data['entity'] in entities_in_split:
                        result[label].append(response_data)

        return result

    def process_responses_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        entity_types: Optional[List[str]] = None,
        prompt_types: Optional[List[str]] = None,
        evaluation_method: str = "string_matching",
        save_splits: bool = True
    ) -> Dict[str, Any]:
        """
        Process responses file and classify all entities.

        Args:
            input_path: Path to responses file
            output_path: Path to save classifications
            entity_types: Entity types to process (None for all)
            prompt_types: Prompt types to consider (None for all)
            evaluation_method: Method for evaluating response quality
            save_splits: Whether to save train/test splits

        Returns:
            Dictionary with all classification results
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

            # Filter by prompt types if specified
            if prompt_types is not None:
                filtered_responses = {
                    prompt_type: responses
                    for prompt_type, responses in entity_responses.items()
                    if prompt_type in prompt_types
                }
                entity_responses = filtered_responses

            # Classify entities
            classifications = self.classify_entities_by_type(
                entity_responses, evaluation_method
            )

            # Create train/test splits
            splits = self.create_train_test_splits(classifications)

            # Store results
            results[entity_type] = {
                'classifications': classifications,
                'splits': splits,
                'statistics': self._compute_type_statistics(classifications)
            }

        # Save results
        save_json(results, output_path, indent=2)

        # Save individual splits if requested
        if save_splits:
            splits_path = Path(output_path).parent / f"splits_{Path(output_path).stem}.json"
            splits_only = {
                entity_type: data['splits']
                for entity_type, data in results.items()
            }
            save_json(splits_only, splits_path, indent=2)

        # Log overall statistics
        total_entities = sum(
            len(data['classifications'])
            for data in results.values()
        )

        total_known = sum(
            len(data['splits']['known']['train']) +
            len(data['splits']['known']['validation']) +
            len(data['splits']['known']['test'])
            for data in results.values()
        )

        total_unknown = sum(
            len(data['splits']['unknown']['train']) +
            len(data['splits']['unknown']['validation']) +
            len(data['splits']['unknown']['test'])
            for data in results.values()
        )

        logger.info(
            f"Classified {total_entities} entities: "
            f"{total_known} known, {total_unknown} unknown"
        )
        logger.info(f"Results saved to: {output_path}")

        return results

    def _compute_type_statistics(
        self,
        classifications: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute statistics for entity type classifications.

        Args:
            classifications: Entity classification results

        Returns:
            Dictionary with statistics
        """
        total_entities = len(classifications)
        known_count = sum(
            1 for result in classifications.values()
            if result['classification'] == 'known'
        )
        unknown_count = sum(
            1 for result in classifications.values()
            if result['classification'] == 'unknown'
        )
        ambiguous_count = sum(
            1 for result in classifications.values()
            if result['classification'] == 'ambiguous'
        )
        refusal_count = sum(
            1 for result in classifications.values()
            if result['classification'] == 'refusal'
        )

        return {
            'total_entities': total_entities,
            'known_count': known_count,
            'unknown_count': unknown_count,
            'ambiguous_count': ambiguous_count,
            'refusal_count': refusal_count,
            'known_ratio': known_count / total_entities if total_entities > 0 else 0,
            'unknown_ratio': unknown_count / total_entities if total_entities > 0 else 0
        }


def create_entity_classifier(
    min_correct_threshold: int = 3,
    test_split_ratio: float = 0.5,
    random_seed: int = 42,
    **kwargs
) -> EntityClassifier:
    """
    Create and return an EntityClassifier instance.

    Args:
        min_correct_threshold: Minimum correct responses for 'known' classification
        test_split_ratio: Ratio for test split
        random_seed: Random seed for reproducibility
        **kwargs: Additional arguments for EntityClassifier

    Returns:
        Configured EntityClassifier instance
    """
    return EntityClassifier(
        min_correct_threshold=min_correct_threshold,
        test_split_ratio=test_split_ratio,
        random_seed=random_seed,
        **kwargs
    )