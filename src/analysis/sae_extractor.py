"""Extract SAE activations from model responses."""

import torch
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from tqdm import tqdm
import gc

try:
    from sae_lens import SAE
except ImportError:
    SAE = None
    logger.warning("sae_lens not available. SAE functionality will be limited.")

from config.model_configs import MODEL_ALIAS_TO_SAE_REPO, LAYER_SPARSITY_WIDTHS
from src.utils.file_utils import load_json, save_json, save_torch_tensor, load_torch_tensor
from src.utils.device_manager import DeviceManager

logger = logging.getLogger(__name__)


class SAEExtractor:
    """Extracts SAE activations from model hidden states."""

    def __init__(
        self,
        model_alias: str,
        device_manager: DeviceManager,
        sae_width: str = "16k",
        batch_size: int = 16
    ):
        """
        Initialize SAE extractor.

        Args:
            model_alias: Model alias for SAE configuration
            device_manager: DeviceManager for GPU handling
            sae_width: SAE width specification
            batch_size: Batch size for processing
        """
        self.model_alias = model_alias
        self.device_manager = device_manager
        self.sae_width = sae_width
        self.batch_size = batch_size

        # Get model configuration
        self.sae_repo_id = MODEL_ALIAS_TO_SAE_REPO.get(model_alias)
        self.layer_sparsity = LAYER_SPARSITY_WIDTHS.get(model_alias, {})

        if not self.sae_repo_id:
            raise ValueError(f"No SAE repository found for model: {model_alias}")

        logger.info(f"SAEExtractor initialized for model: {model_alias}")

    def get_sae_id(self, layer: int) -> str:
        """
        Get SAE ID for a specific layer.

        Args:
            layer: Layer number

        Returns:
            SAE ID string
        """
        if self.model_alias == 'gemma-2b-it':
            if layer != 13:
                raise ValueError("Only layer 13 available for gemma-2b-it")
            return "gemma-2b-it-res-jb"

        elif 'llama' in self.model_alias.lower():
            return f"l{layer-1}r_8x"

        elif self.model_alias == 'gemma-2-9b-it':
            if layer not in [10, 21, 32]:
                raise ValueError("Only layers 10, 21, 32 available for gemma-2-9b-it")
            sae_sparsity = self.layer_sparsity[layer-1][self.sae_width]
            return f"layer_{layer-1}/width_{self.sae_width}/average_l0_{sae_sparsity}"

        else:
            # Default Gemma format
            if layer-1 not in self.layer_sparsity:
                raise ValueError(f"Layer {layer} not available for {self.model_alias}")
            sae_sparsity = self.layer_sparsity[layer-1][self.sae_width]
            return f"layer_{layer-1}/width_{self.sae_width}/average_l0_{sae_sparsity}"

    def load_sae(self, layer: int) -> Optional[SAE]:
        """
        Load SAE for a specific layer.

        Args:
            layer: Layer number

        Returns:
            Loaded SAE instance or None if failed
        """
        if SAE is None:
            logger.error("sae_lens not available")
            return None

        try:
            sae_id = self.get_sae_id(layer)
            sae = SAE.from_pretrained(
                release=self.sae_repo_id,
                sae_id=sae_id,
                device=self.device_manager.primary_device
            )
            logger.info(f"Loaded SAE for layer {layer}: {sae_id}")
            return sae

        except Exception as e:
            logger.error(f"Failed to load SAE for layer {layer}: {e}")
            return None

    def extract_activations_from_model(
        self,
        model,
        tokenized_prompts: torch.Tensor,
        layers: List[int],
        position_index: int = -1
    ) -> Dict[int, torch.Tensor]:
        """
        Extract hidden state activations from model.

        Args:
            model: Language model (HookedTransformer or transformers)
            tokenized_prompts: Tokenized input prompts
            layers: List of layers to extract
            position_index: Token position to extract (-1 for last)

        Returns:
            Dictionary mapping layer -> activations tensor
        """
        activations = {}

        try:
            with torch.no_grad():
                if hasattr(model, 'run_with_cache'):
                    # HookedTransformer
                    _, cache = model.run_with_cache(tokenized_prompts)

                    for layer in layers:
                        # Get residual stream activations
                        layer_acts = cache[f'blocks.{layer-1}.hook_resid_pre']
                        if position_index == -1:
                            activations[layer] = layer_acts[:, -1, :].detach()
                        else:
                            activations[layer] = layer_acts[:, position_index, :].detach()

                else:
                    # Transformers model - requires custom hooks
                    raise NotImplementedError("Transformers model activation extraction not implemented")

        except Exception as e:
            logger.error(f"Error extracting activations: {e}")

        return activations

    def extract_sae_features(
        self,
        activations: torch.Tensor,
        layer: int
    ) -> Optional[torch.Tensor]:
        """
        Extract SAE features from activations.

        Args:
            activations: Hidden state activations
            layer: Layer number

        Returns:
            SAE feature activations or None if failed
        """
        sae = self.load_sae(layer)
        if sae is None:
            return None

        try:
            with torch.no_grad():
                sae_features = sae.encode(activations)
                return sae_features.detach()

        except Exception as e:
            logger.error(f"Error extracting SAE features for layer {layer}: {e}")
            return None

        finally:
            # Clean up SAE from memory
            del sae
            torch.cuda.empty_cache()

    def process_response_data(
        self,
        model,
        tokenizer,
        response_data: List[Dict[str, Any]],
        layers: List[int],
        use_formatted_prompt: bool = False,
        show_progress: bool = True
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Process response data and extract SAE features.

        Args:
            model: Language model
            tokenizer: Model tokenizer
            response_data: List of response dictionaries
            layers: List of layers to process
            use_formatted_prompt: Whether to use formatted prompts
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with layer -> {entity_data, sae_features} mapping
        """
        logger.info(f"Processing {len(response_data)} responses for SAE extraction")

        results = {layer: {'entity_data': [], 'sae_features': []} for layer in layers}

        # Process in batches
        num_batches = (len(response_data) + self.batch_size - 1) // self.batch_size

        progress_bar = tqdm(
            range(num_batches),
            desc="Extracting SAE features",
            disable=not show_progress
        )

        for batch_idx in progress_bar:
            start_idx = batch_idx * self.batch_size
            end_idx = min((batch_idx + 1) * self.batch_size, len(response_data))

            batch_data = response_data[start_idx:end_idx]

            try:
                # Extract prompts
                if use_formatted_prompt and 'formatted_prompt' in batch_data[0]:
                    prompts = [item['formatted_prompt'] for item in batch_data]
                else:
                    prompts = [item['prompt'] for item in batch_data]

                # Tokenize prompts
                if hasattr(model, 'to_tokens'):
                    tokenized = model.to_tokens(prompts)
                else:
                    encoded = tokenizer(
                        prompts,
                        return_tensors='pt',
                        padding=True,
                        truncation=True,
                        max_length=512
                    )
                    tokenized = encoded.input_ids.to(self.device_manager.primary_device)

                # Extract activations
                activations = self.extract_activations_from_model(
                    model, tokenized, layers
                )

                # Extract SAE features for each layer
                for layer in layers:
                    if layer in activations:
                        sae_features = self.extract_sae_features(
                            activations[layer], layer
                        )

                        if sae_features is not None:
                            results[layer]['entity_data'].extend(batch_data)
                            results[layer]['sae_features'].append(sae_features)

                # Clean up
                del tokenized, activations
                torch.cuda.empty_cache()

            except Exception as e:
                logger.error(f"Error processing batch {batch_idx}: {e}")
                continue

        # Concatenate features for each layer
        for layer in layers:
            if results[layer]['sae_features']:
                results[layer]['sae_features'] = torch.cat(
                    results[layer]['sae_features'], dim=0
                )
                logger.info(
                    f"Layer {layer}: {results[layer]['sae_features'].shape[0]} samples, "
                    f"{results[layer]['sae_features'].shape[1]} features"
                )
            else:
                logger.warning(f"No SAE features extracted for layer {layer}")
                results[layer]['sae_features'] = torch.empty(0)

        return results

    def process_classified_data(
        self,
        model,
        tokenizer,
        classifications_path: Union[str, Path],
        responses_path: Union[str, Path],
        output_path: Union[str, Path],
        entity_types: Optional[List[str]] = None,
        layers: Optional[List[int]] = None,
        splits: List[str] = ['train', 'test'],
        use_formatted_prompt: bool = False
    ) -> Dict[str, Any]:
        """
        Process classified data and extract SAE features.

        Args:
            model: Language model
            tokenizer: Model tokenizer
            classifications_path: Path to classification results
            responses_path: Path to response data
            output_path: Path to save SAE features
            entity_types: Entity types to process
            layers: Layers to process (None for all available)
            splits: Data splits to process
            use_formatted_prompt: Whether to use formatted prompts

        Returns:
            Dictionary with extraction results
        """
        # Load data
        classifications = load_json(classifications_path)
        responses_data = load_json(responses_path)

        # Set default layers if not specified
        if layers is None:
            if self.model_alias == 'gemma-2b-it':
                layers = [13]
            elif self.model_alias == 'gemma-2-9b-it':
                layers = [10, 21, 32]
            else:
                # Use a subset of available layers
                max_layers = 18 if 'gemma-2-2b' in self.model_alias else 32
                layers = list(range(1, min(max_layers, 20)))

        # Filter entity types
        if entity_types is not None:
            classifications = {k: v for k, v in classifications.items() if k in entity_types}
            responses_data = {k: v for k, v in responses_data.items() if k in entity_types}

        results = {}

        for entity_type in classifications.keys():
            logger.info(f"Processing entity type: {entity_type}")

            entity_results = {}

            for split in splits:
                logger.info(f"  Processing split: {split}")

                # Get entities for this split
                split_data = classifications[entity_type]['splits']
                known_entities = split_data['known'][split]
                unknown_entities = split_data['unknown'][split]

                # Collect response data for these entities
                all_responses = []
                for prompt_type, responses in responses_data[entity_type].items():
                    for response in responses:
                        entity = response['entity']
                        if entity in known_entities:
                            response['label'] = 'known'
                            all_responses.append(response)
                        elif entity in unknown_entities:
                            response['label'] = 'unknown'
                            all_responses.append(response)

                if all_responses:
                    # Extract SAE features
                    sae_results = self.process_response_data(
                        model, tokenizer, all_responses, layers, use_formatted_prompt
                    )
                    entity_results[split] = sae_results

            results[entity_type] = entity_results

        # Save results
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save metadata
        metadata = {
            'model_alias': self.model_alias,
            'sae_repo_id': self.sae_repo_id,
            'sae_width': self.sae_width,
            'layers': layers,
            'entity_types': list(results.keys()),
            'splits': splits
        }

        save_json(metadata, output_path.parent / 'sae_metadata.json')

        # Save feature tensors separately for each layer and split
        for entity_type, entity_data in results.items():
            for split, split_data in entity_data.items():
                for layer, layer_data in split_data.items():
                    if len(layer_data['sae_features']) > 0:
                        # Save features
                        features_path = output_path.parent / f"sae_features_{entity_type}_{split}_layer{layer}.pt"
                        save_torch_tensor(layer_data['sae_features'], features_path)

                        # Save entity data
                        data_path = output_path.parent / f"entity_data_{entity_type}_{split}_layer{layer}.json"
                        save_json(layer_data['entity_data'], data_path)

        # Save summary
        save_json(results, output_path, indent=2)

        logger.info(f"SAE extraction complete. Results saved to: {output_path.parent}")

        return results


def create_sae_extractor(
    model_alias: str,
    device_manager: DeviceManager,
    **kwargs
) -> SAEExtractor:
    """
    Create and return an SAEExtractor instance.

    Args:
        model_alias: Model alias for configuration
        device_manager: DeviceManager instance
        **kwargs: Additional arguments for SAEExtractor

    Returns:
        Configured SAEExtractor instance
    """
    return SAEExtractor(
        model_alias=model_alias,
        device_manager=device_manager,
        **kwargs
    )