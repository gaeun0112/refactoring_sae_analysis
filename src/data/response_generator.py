"""Generate model responses for prompts."""

import torch
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from tqdm import tqdm
import gc

from src.utils.file_utils import load_json, save_json
from src.utils.device_manager import DeviceManager

logger = logging.getLogger(__name__)


class ResponseGenerator:
    """Generates model responses for given prompts."""

    def __init__(
        self,
        model,
        tokenizer,
        device_manager: DeviceManager,
        max_new_tokens: int = 50,
        batch_size: int = 8,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        pad_token_id: Optional[int] = None
    ):
        """
        Initialize response generator.

        Args:
            model: Language model (HookedTransformer or transformers model)
            tokenizer: Model tokenizer
            device_manager: DeviceManager for GPU handling
            max_new_tokens: Maximum number of tokens to generate
            batch_size: Batch size for generation
            do_sample: Whether to use sampling
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            pad_token_id: Padding token ID
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device_manager = device_manager
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p

        # Set pad token if not provided
        if pad_token_id is None:
            if self.tokenizer.pad_token_id is not None:
                self.pad_token_id = self.tokenizer.pad_token_id
            else:
                self.pad_token_id = self.tokenizer.eos_token_id
        else:
            self.pad_token_id = pad_token_id

        # Configure tokenizer
        self.tokenizer.pad_token_id = self.pad_token_id
        self.tokenizer.padding_side = 'left'

        logger.info(f"ResponseGenerator initialized with batch_size={batch_size}")

    def _tokenize_prompts(self, prompts: List[str]) -> torch.Tensor:
        """
        Tokenize list of prompts.

        Args:
            prompts: List of prompt strings

        Returns:
            Tokenized prompts tensor
        """
        # Use model's tokenization method if available (for HookedTransformer)
        if hasattr(self.model, 'to_tokens'):
            return self.model.to_tokens(prompts)
        else:
            # Use tokenizer directly
            encoded = self.tokenizer(
                prompts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            )
            return encoded.input_ids.to(self.device_manager.primary_device)

    def _generate_batch(self, tokenized_prompts: torch.Tensor) -> List[str]:
        """
        Generate responses for a batch of tokenized prompts.

        Args:
            tokenized_prompts: Batch of tokenized prompts

        Returns:
            List of generated response strings
        """
        try:
            if hasattr(self.model, 'generate'):
                # Use model's generate method (HookedTransformer or transformers)
                with torch.no_grad():
                    generated = self.model.generate(
                        tokenized_prompts,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=self.do_sample,
                        temperature=self.temperature if self.do_sample else None,
                        top_p=self.top_p if self.do_sample else None,
                        pad_token_id=self.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        attention_mask=tokenized_prompts != self.pad_token_id
                    )

                # Decode generated sequences
                if hasattr(self.model, 'to_string'):
                    # HookedTransformer
                    responses = [self.model.to_string(seq) for seq in generated]
                else:
                    # transformers model
                    responses = self.tokenizer.batch_decode(
                        generated, skip_special_tokens=True
                    )

            else:
                raise ValueError("Model does not have a generate method")

            return responses

        except Exception as e:
            logger.error(f"Error in batch generation: {e}")
            # Return empty responses for failed batch
            return [""] * len(tokenized_prompts)

    def generate_responses(
        self,
        prompts: List[str],
        show_progress: bool = True
    ) -> List[str]:
        """
        Generate responses for list of prompts.

        Args:
            prompts: List of prompt strings
            show_progress: Whether to show progress bar

        Returns:
            List of generated response strings
        """
        logger.info(f"Generating responses for {len(prompts)} prompts")

        all_responses = []
        self.model.eval()

        # Process in batches
        num_batches = (len(prompts) + self.batch_size - 1) // self.batch_size

        progress_bar = tqdm(
            range(num_batches),
            desc="Generating responses",
            disable=not show_progress
        )

        for i in progress_bar:
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(prompts))

            batch_prompts = prompts[start_idx:end_idx]

            try:
                # Tokenize batch
                tokenized_batch = self._tokenize_prompts(batch_prompts)

                # Generate responses
                batch_responses = self._generate_batch(tokenized_batch)

                all_responses.extend(batch_responses)

                # Clean up GPU memory
                del tokenized_batch
                torch.cuda.empty_cache()

            except Exception as e:
                logger.error(f"Error processing batch {i}: {e}")
                # Add empty responses for failed batch
                all_responses.extend([""] * len(batch_prompts))

            # Update progress
            progress_bar.set_postfix({"completed": len(all_responses)})

        logger.info(f"Generated {len(all_responses)} responses")

        return all_responses

    def generate_responses_for_prompt_data(
        self,
        prompt_data: List[Dict[str, Any]],
        prompt_key: str = 'prompt',
        formatted_prompt_key: str = 'formatted_prompt',
        use_formatted: bool = False,
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate responses for prompt data dictionaries.

        Args:
            prompt_data: List of prompt dictionaries
            prompt_key: Key for prompt text in dictionaries
            formatted_prompt_key: Key for formatted prompt text
            use_formatted: Whether to use formatted prompts (for chat models)
            show_progress: Whether to show progress bar

        Returns:
            List of prompt dictionaries with added responses
        """
        # Extract prompts
        if use_formatted and formatted_prompt_key in prompt_data[0]:
            prompts = [item[formatted_prompt_key] for item in prompt_data]
        else:
            prompts = [item[prompt_key] for item in prompt_data]

        # Generate responses
        responses = self.generate_responses(prompts, show_progress=show_progress)

        # Add responses to prompt data
        enriched_data = []
        for prompt_item, response in zip(prompt_data, responses):
            enriched_item = prompt_item.copy()
            enriched_item['generated_response'] = response
            enriched_item['used_formatted_prompt'] = use_formatted
            enriched_data.append(enriched_item)

        return enriched_data

    def process_prompt_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        entity_types: Optional[List[str]] = None,
        prompt_types: Optional[List[str]] = None,
        use_formatted: bool = False,
        save_intermediate: bool = True
    ) -> Dict[str, Any]:
        """
        Process prompt file and generate responses.

        Args:
            input_path: Path to input prompt file
            output_path: Path to save responses
            entity_types: Entity types to process (None for all)
            prompt_types: Prompt types to process (None for all)
            use_formatted: Whether to use formatted prompts
            save_intermediate: Whether to save intermediate results

        Returns:
            Dictionary with generated responses
        """
        logger.info(f"Processing prompt file: {input_path}")

        # Load prompt data
        prompt_data = load_json(input_path)

        # Filter by entity types if specified
        if entity_types is not None:
            filtered_data = {
                entity_type: prompts
                for entity_type, prompts in prompt_data.items()
                if entity_type in entity_types
            }
            prompt_data = filtered_data

        results = {}

        for entity_type, entity_prompts in prompt_data.items():
            logger.info(f"Processing entity type: {entity_type}")

            entity_results = {}

            # Filter by prompt types if specified
            if prompt_types is not None:
                filtered_prompts = {
                    prompt_type: prompts
                    for prompt_type, prompts in entity_prompts.items()
                    if prompt_type in prompt_types
                }
                entity_prompts = filtered_prompts

            for prompt_type, prompts in entity_prompts.items():
                logger.info(f"  Processing prompt type: {prompt_type}")

                # Generate responses
                responses_data = self.generate_responses_for_prompt_data(
                    prompts,
                    use_formatted=use_formatted,
                    show_progress=True
                )

                entity_results[prompt_type] = responses_data

                # Save intermediate results if requested
                if save_intermediate:
                    intermediate_path = Path(output_path).parent / f"intermediate_{entity_type}_{prompt_type}.json"
                    save_json(responses_data, intermediate_path)

                # Clean up memory
                gc.collect()
                torch.cuda.empty_cache()

            results[entity_type] = entity_results

        # Save final results
        save_json(results, output_path, indent=2)

        # Calculate statistics
        total_prompts = sum(
            sum(len(prompts) for prompts in entity_dict.values())
            for entity_dict in results.values()
        )

        logger.info(f"Generated responses for {total_prompts} total prompts")
        logger.info(f"Results saved to: {output_path}")

        return results

    def evaluate_responses(
        self,
        responses_data: List[Dict[str, Any]],
        max_response_length: int = 200,
        min_response_length: int = 1
    ) -> Dict[str, Any]:
        """
        Evaluate generated responses for quality metrics.

        Args:
            responses_data: List of response dictionaries
            max_response_length: Maximum acceptable response length
            min_response_length: Minimum acceptable response length

        Returns:
            Dictionary with evaluation metrics
        """
        total_responses = len(responses_data)
        empty_responses = 0
        too_long_responses = 0
        too_short_responses = 0
        response_lengths = []

        for item in responses_data:
            response = item.get('generated_response', '')

            if not response or response.strip() == '':
                empty_responses += 1
            else:
                length = len(response.split())
                response_lengths.append(length)

                if length > max_response_length:
                    too_long_responses += 1
                elif length < min_response_length:
                    too_short_responses += 1

        avg_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0

        metrics = {
            'total_responses': total_responses,
            'empty_responses': empty_responses,
            'too_long_responses': too_long_responses,
            'too_short_responses': too_short_responses,
            'valid_responses': total_responses - empty_responses - too_long_responses - too_short_responses,
            'empty_rate': empty_responses / total_responses,
            'average_length': avg_length,
            'min_length': min(response_lengths) if response_lengths else 0,
            'max_length': max(response_lengths) if response_lengths else 0
        }

        logger.info(f"Response evaluation: {metrics['valid_responses']}/{total_responses} valid responses")

        return metrics


def create_response_generator(
    model,
    tokenizer,
    device_manager: DeviceManager,
    **kwargs
) -> ResponseGenerator:
    """
    Create and return a ResponseGenerator instance.

    Args:
        model: Language model
        tokenizer: Model tokenizer
        device_manager: DeviceManager instance
        **kwargs: Additional arguments for ResponseGenerator

    Returns:
        Configured ResponseGenerator instance
    """
    return ResponseGenerator(
        model=model,
        tokenizer=tokenizer,
        device_manager=device_manager,
        **kwargs
    )