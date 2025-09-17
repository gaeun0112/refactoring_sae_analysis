"""Generate prompts from entity and attribute data."""

import logging
import copy
import random
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path

from config.model_configs import (
    get_relations_for_model, get_prompt_template, get_chat_template,
    ENTITY_TYPE_TO_TOKEN_POS, RELATION_TYPE_TO_TOKEN_POS
)
from src.utils.file_utils import load_json, save_json

logger = logging.getLogger(__name__)


class PromptGenerator:
    """Generates prompts from entity and attribute data."""

    def __init__(
        self,
        model_alias: str,
        random_seed: int = 42,
    ):
        """
        Initialize prompt generator.

        Args:
            model_alias: Model alias for configuration
            random_seed: Random seed for reproducibility
        """
        self.model_alias = model_alias
        self.random_seed = random_seed
        random.seed(random_seed)

        # Get model-specific configurations
        self.prompt_template = get_prompt_template(model_alias, 'base')
        self.steering_template = get_prompt_template(model_alias, 'steering')
        self.chat_template = get_chat_template(model_alias)

        logger.info(f"PromptGenerator initialized for model: {model_alias}")

    def load_entity_data(self, input_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        Load entity data from input file.

        Args:
            input_path: Path to input JSON file containing entity data

        Returns:
            List of entity queries with metadata

        Expected input format:
        [
            {
                "entity": "Entity Name",
                "entity_type": "movie",
                "prompt_type": "movie_directors",
                "correct_answer": "Director Name",
                "string_matching_sampled_labels": ["correct", "incorrect", ...]
            },
            ...
        ]
        """
        input_path = Path(input_path)

        try:
            entity_data = load_json(input_path)
            logger.info(f"Loaded {len(entity_data)} entity queries from {input_path}")

            # Validate data format
            required_keys = ['entity', 'entity_type', 'prompt_type', 'correct_answer']
            for i, query in enumerate(entity_data):
                missing_keys = [key for key in required_keys if key not in query]
                if missing_keys:
                    raise ValueError(
                        f"Query {i} missing required keys: {missing_keys}"
                    )

            return entity_data

        except Exception as e:
            logger.error(f"Error loading entity data from {input_path}: {e}")
            raise

    def filter_entities_by_type(
        self,
        entity_data: List[Dict[str, Any]],
        entity_types: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Filter entities by specified types.

        Args:
            entity_data: List of entity queries
            entity_types: List of entity types to keep

        Returns:
            Filtered entity data
        """
        filtered_data = [
            query for query in entity_data
            if query['entity_type'] in entity_types
        ]

        logger.info(
            f"Filtered from {len(entity_data)} to {len(filtered_data)} queries "
            f"for entity types: {entity_types}"
        )

        return filtered_data

    def get_valid_entities(
        self,
        entity_data: List[Dict[str, Any]],
        entity_type: str,
        tokenizer,
        fixed_length: bool = False
    ) -> Dict[str, List[str]]:
        """
        Get valid entities based on tokenization constraints.

        Args:
            entity_data: List of entity queries
            entity_type: Entity type to process
            tokenizer: Model tokenizer
            fixed_length: Whether to enforce fixed token length

        Returns:
            Dictionary with entity lists (not classified yet)
        """
        # Filter by entity type
        queries = [q for q in entity_data if q['entity_type'] == entity_type]

        # Get unique entities
        all_entities = list(set(q['entity'] for q in queries))

        valid_entities = []
        entity_token_pos = ENTITY_TYPE_TO_TOKEN_POS.get(entity_type, 4)

        for entity in all_entities:
            # Test tokenization
            test_prompt = f'The {entity_type} {entity}'
            tokenized = tokenizer.encode(test_prompt)

            if fixed_length:
                # Check if tokenization matches expected length
                if len(tokenized) == entity_token_pos + 1:
                    valid_entities.append(entity)
            else:
                # Accept all entities that can be tokenized
                valid_entities.append(entity)

        logger.info(
            f"Entity type '{entity_type}': {len(valid_entities)} valid entities "
            f"from {len(all_entities)} total entities"
        )

        return {'all': valid_entities}

    def create_base_prompts(
        self,
        entity_data: List[Dict[str, Any]],
        entity_type: str,
        valid_entities: List[str],
        relations_model_type: str = 'base',
        fixed_relation_length: bool = False,
        tokenizer=None
    ) -> List[Dict[str, Any]]:
        """
        Create base model prompts for entities and relations.

        Args:
            entity_data: List of entity queries
            entity_type: Entity type to process
            valid_entities: List of valid entities
            relations_model_type: 'base' or 'it' for relation types
            fixed_relation_length: Whether to filter by relation length
            tokenizer: Model tokenizer (required if fixed_relation_length=True)

        Returns:
            List of prompt dictionaries
        """
        # Get relations for this entity type and model
        relations = get_relations_for_model(self.model_alias, entity_type)

        if fixed_relation_length and tokenizer:
            # Filter relations by tokenization length
            valid_relations = {}
            relation_token_pos = RELATION_TYPE_TO_TOKEN_POS.get(entity_type, 3)

            for prompt_type, relation in relations.items():
                # Test tokenization with "The" prefix
                test_text = f"The {relation}"
                tokenized = tokenizer.encode(test_text)

                if len(tokenized) == relation_token_pos + 2:  # +2 for "The" and relation
                    valid_relations[prompt_type] = relation

            relations = valid_relations

        # Create reverse mapping for lookup
        relations_to_type = {relation: prompt_type for prompt_type, relation in relations.items()}

        prompts = []

        for entity in valid_entities:
            for relation in relations.values():
                # Create prompt using template
                prompt_text = self.prompt_template.format(
                    entity_name=entity,
                    entity_type=entity_type,
                    relation=relation
                )

                # Find corresponding answer from entity_data
                answer = None
                prompt_type = relations_to_type[relation]

                for query in entity_data:
                    if (query['entity'] == entity and
                        query['entity_type'] == entity_type and
                        query['prompt_type'] == prompt_type):
                        # Extract answer (last part after comma)
                        answer = ' ' + query['correct_answer'].split(',')[-1].strip()
                        break

                if answer is not None:
                    prompts.append({
                        'entity': entity,
                        'entity_type': entity_type,
                        'prompt_type': prompt_type,
                        'relation': relation,
                        'prompt': prompt_text,
                        'answer': answer,
                        'model_type': relations_model_type
                    })

        # Shuffle prompts for randomization
        random.shuffle(prompts)

        logger.info(
            f"Created {len(prompts)} base prompts for entity type '{entity_type}'"
        )

        return prompts

    def create_chat_prompts(
        self,
        base_prompts: List[Dict[str, Any]],
        tokenizer
    ) -> List[Dict[str, Any]]:
        """
        Create chat model prompts using conversation templates.

        Args:
            base_prompts: List of base prompt dictionaries
            tokenizer: Model tokenizer

        Returns:
            List of chat prompt dictionaries
        """
        chat_prompts = []

        for prompt_data in base_prompts:
            # Create conversation
            conversation = copy.deepcopy(self.chat_template)
            conversation[0]['content'] = prompt_data['prompt']

            # Apply chat template
            formatted_prompt = tokenizer.apply_chat_template(
                conversation, tokenize=False
            ).replace(tokenizer.bos_token, '')

            # Remove trailing tokens if present
            if formatted_prompt.endswith('<end_of_turn>\n'):
                formatted_prompt = formatted_prompt[:-len('<end_of_turn>\n')]

            chat_prompt_data = prompt_data.copy()
            chat_prompt_data.update({
                'formatted_prompt': formatted_prompt,
                'conversation': conversation,
                'model_type': 'chat'
            })

            chat_prompts.append(chat_prompt_data)

        logger.info(f"Created {len(chat_prompts)} chat prompts")

        return chat_prompts

    def create_steering_prompts(
        self,
        entities: List[str],
        entity_type: str,
        tokenizer,
        use_chat_format: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Create prompts for steering experiments.

        Args:
            entities: List of entities
            entity_type: Entity type
            tokenizer: Model tokenizer
            use_chat_format: Whether to use chat format

        Returns:
            List of steering prompt dictionaries
        """
        steering_prompts = []

        for entity in entities:
            # Create steering prompt
            prompt_text = self.steering_template.format(
                entity_type=entity_type,
                entity_name=entity
            )

            prompt_data = {
                'entity': entity,
                'entity_type': entity_type,
                'prompt': prompt_text,
                'model_type': 'steering'
            }

            if use_chat_format:
                # Create conversation for chat models
                conversation = copy.deepcopy(self.chat_template)
                conversation[0]['content'] = prompt_text

                formatted_prompt = tokenizer.apply_chat_template(
                    conversation, tokenize=False
                ).replace(tokenizer.bos_token, '')

                if formatted_prompt.endswith('<end_of_turn>\n'):
                    formatted_prompt = formatted_prompt[:-len('<end_of_turn>\n')]

                prompt_data.update({
                    'formatted_prompt': formatted_prompt,
                    'conversation': conversation,
                    'model_type': 'steering_chat'
                })

            steering_prompts.append(prompt_data)

        logger.info(
            f"Created {len(steering_prompts)} steering prompts for entity type '{entity_type}'"
        )

        return steering_prompts

    def generate_prompts_for_entity_type(
        self,
        entity_data: List[Dict[str, Any]],
        entity_type: str,
        tokenizer,
        include_chat: bool = True,
        include_steering: bool = True,
        fixed_constraints: bool = False
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Generate all types of prompts for a specific entity type.

        Args:
            entity_data: Entity data from input file
            entity_type: Entity type to process
            tokenizer: Model tokenizer
            include_chat: Whether to generate chat prompts
            include_steering: Whether to generate steering prompts
            fixed_constraints: Whether to apply fixed length constraints

        Returns:
            Dictionary with different prompt types
        """
        logger.info(f"Generating prompts for entity type: {entity_type}")

        # Get valid entities
        valid_entities_dict = self.get_valid_entities(
            entity_data, entity_type, tokenizer, fixed_length=fixed_constraints
        )
        valid_entities = valid_entities_dict['all']

        if not valid_entities:
            logger.warning(f"No valid entities found for type '{entity_type}'")
            return {}

        results = {}

        # Generate base prompts
        base_prompts = self.create_base_prompts(
            entity_data,
            entity_type,
            valid_entities,
            relations_model_type='base',
            fixed_relation_length=fixed_constraints,
            tokenizer=tokenizer
        )
        results['base'] = base_prompts

        # Generate chat prompts if requested
        if include_chat:
            chat_prompts = self.create_chat_prompts(base_prompts, tokenizer)
            results['chat'] = chat_prompts

        # Generate steering prompts if requested
        if include_steering:
            steering_prompts = self.create_steering_prompts(
                valid_entities,
                entity_type,
                tokenizer,
                use_chat_format=include_chat
            )
            results['steering'] = steering_prompts

        logger.info(
            f"Generated prompt types for '{entity_type}': {list(results.keys())}"
        )

        return results

    def generate_all_prompts(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        entity_types: List[str],
        tokenizer,
        include_chat: bool = True,
        include_steering: bool = True,
        fixed_constraints: bool = False
    ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        Generate prompts for all entity types and save to file.

        Args:
            input_path: Path to input entity data
            output_path: Path to save generated prompts
            entity_types: List of entity types to process
            tokenizer: Model tokenizer
            include_chat: Whether to generate chat prompts
            include_steering: Whether to generate steering prompts
            fixed_constraints: Whether to apply fixed length constraints

        Returns:
            Dictionary with all generated prompts
        """
        logger.info("Starting prompt generation for all entity types")

        # Load entity data
        entity_data = self.load_entity_data(input_path)

        # Filter by entity types
        filtered_data = self.filter_entities_by_type(entity_data, entity_types)

        all_prompts = {}

        # Generate prompts for each entity type
        for entity_type in entity_types:
            entity_prompts = self.generate_prompts_for_entity_type(
                filtered_data,
                entity_type,
                tokenizer,
                include_chat=include_chat,
                include_steering=include_steering,
                fixed_constraints=fixed_constraints
            )

            if entity_prompts:
                all_prompts[entity_type] = entity_prompts

        # Save results
        save_json(all_prompts, output_path, indent=2)

        # Log summary
        total_prompts = sum(
            sum(len(prompts) for prompts in entity_dict.values())
            for entity_dict in all_prompts.values()
        )

        logger.info(f"Generated {total_prompts} total prompts for {len(all_prompts)} entity types")
        logger.info(f"Prompts saved to: {output_path}")

        return all_prompts


def create_prompt_generator(model_alias: str, random_seed: int = 42) -> PromptGenerator:
    """
    Create and return a PromptGenerator instance.

    Args:
        model_alias: Model alias for configuration
        random_seed: Random seed for reproducibility

    Returns:
        Configured PromptGenerator instance
    """
    return PromptGenerator(model_alias=model_alias, random_seed=random_seed)