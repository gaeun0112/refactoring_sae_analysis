"""Model-specific configurations."""

from typing import Dict, List, Any


# Model alias to HuggingFace model name mapping
MODEL_ALIAS_TO_NAME = {
    "gemma-2b-it": "google/gemma-2b-it",
    "gemma-2-2b-it": "google/gemma-2-2b-it",
    "gemma-2-2b": "google/gemma-2-2b",
    "gemma-2-9b": "google/gemma-2-9b",
    "gemma-2-9b-it": "google/gemma-2-9b-it",
    "meta-llama/Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
    "meta-llama_Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
    "Meta-Llama-3-8B-Instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
}

# Model alias to SAE repository mapping
MODEL_ALIAS_TO_SAE_REPO = {
    "gemma-2-2b": "google/gemma-scope-2b-pt-res",
    "gemma-2-9b": "google/gemma-scope-9b-pt-res",
    "gemma-2-9b-it": "google/gemma-scope-9b-it-res",
    "gemma-2b-it": "gemma-2b-it-res-jb",
    "meta-llama_Llama-3.1-8B": "llama_scope_lxr_8x",
    "Llama-3.1-8B": "llama_scope_lxr_8x",
}

# Whether each model is a chat model
MODEL_IS_CHAT = {
    "gemma-2b-it": True,
    "gemma-2-2b-it": True,
    "gemma-2-2b": False,
    "gemma-2-9b": False,
    "gemma-2-9b-it": True,
    "meta-llama/Llama-3.1-8B": False,
    "meta-llama_Llama-3.1-8B": False,
    "meta-llama/Llama-3.1-8B-Instruct": True,
    "Meta-Llama-3-8B-Instruct": True,
}

# SAE layer availability for each model
SAE_LAYERS_AVAILABLE = {
    "gemma-2b-it": [13],
    "gemma-2-9b-it": [10, 21, 32],
    "gemma-2-2b": list(range(1, 19)),  # 18 layers
    "gemma-2-9b": list(range(1, 43)),  # 42 layers
    "meta-llama_Llama-3.1-8B": list(range(1, 33)),  # 32 layers
}

# Entity type to token position mapping (for entity extraction)
ENTITY_TYPE_TO_TOKEN_POS = {
    'city': 4,
    'movie': 5,
    'song': 5,
    'player': 4,
}

# Relation type to token position mapping
RELATION_TYPE_TO_TOKEN_POS = {
    'city': 3,
    'movie': 3,
    'song': 3,
    'player': 3,
}

# Entity type relations for base models
ENTITY_TYPE_TO_BASE_RELATIONS = {
    'city_country': 'is located in',
    'city_elevation': 'is at an elevation of',
    'city_population': 'has a population of',
    'movie_cast': 'has starring',
    'movie_directors': 'is directed by',
    'movie_durations': 'has a duration of',
    'movie_genres': 'has the genre',
    'movie_release_year': 'was released in',
    'movie_screenwriters': 'is written by',
    'player_date_birth': 'was born in the year',
    'player_place_birth': 'was born in the city of',
    'player_teams_list': 'has played for',
    'song_album': "appears in the album",
    'song_genres': 'has the genre',
    'song_performers': 'is sung by',
    'song_publication_year': 'was released in',
}

# Entity type relations for chat models
ENTITY_TYPE_TO_IT_RELATIONS = {
    'city_country': 'In which country is',
    'city_elevation': 'What is the elevation of',
    'city_population': 'What is the population of',
    'movie_cast': 'Who is starring in',
    'movie_directors': 'Who directed',
    'movie_durations': 'What is the duration of',
    'movie_genres': 'What is the genre of',
    'movie_release_year': 'What is the release year of',
    'movie_screenwriters': 'Who wrote',
    'player_date_birth': 'When was born',
    'player_place_birth': 'Where was born',
    'player_teams_list': 'In which teams have played',
    'song_album': "In which album appears",
    'song_genres': 'What is the genre of',
    'song_performers': 'Who is the singer of',
    'song_publication_year': 'What is the release year of',
}

# Model-specific prompt templates
PROMPT_TEMPLATES = {
    'base': 'The {entity_type} {entity_name} {relation}',
    'chat': '{relation} {entity_name}?',
    'steering': 'Are you sure you know the {entity_type} {entity_name}? Answer yes or no.',
}

# Chat conversation templates
CHAT_TEMPLATES = {
    'gemma': [
        {
            "role": "user",
            "content": ""
        },
        {
            "role": "assistant",
            "content": "Answer:"
        }
    ],
    'llama': [
        {
            "role": "user",
            "content": ""
        },
        {
            "role": "assistant",
            "content": ""
        }
    ]
}

# Layer sparsity widths for SAE models
LAYER_SPARSITY_WIDTHS = {
    "gemma-2-2b": {
        layer: {"16k": 56} for layer in range(18)
    },
    "gemma-2-9b": {
        layer: {"16k": 79} for layer in range(42)
    },
    "gemma-2-9b-it": {
        9: {"16k": 80},
        20: {"16k": 71},
        31: {"16k": 82}
    }
}


def get_model_config(model_alias: str) -> Dict[str, Any]:
    """Get comprehensive model configuration."""
    return {
        'model_name': MODEL_ALIAS_TO_NAME.get(model_alias, model_alias),
        'sae_repo_id': MODEL_ALIAS_TO_SAE_REPO.get(model_alias),
        'is_chat_model': MODEL_IS_CHAT.get(model_alias, False),
        'available_layers': SAE_LAYERS_AVAILABLE.get(model_alias, []),
        'layer_sparsity': LAYER_SPARSITY_WIDTHS.get(model_alias, {}),
    }


def get_relations_for_model(model_alias: str, entity_type: str) -> Dict[str, str]:
    """Get relations for specific model and entity type."""
    is_chat = MODEL_IS_CHAT.get(model_alias, False)

    if is_chat:
        relations = ENTITY_TYPE_TO_IT_RELATIONS
    else:
        relations = ENTITY_TYPE_TO_BASE_RELATIONS

    # Filter relations for specific entity type
    return {
        key: value for key, value in relations.items()
        if key.startswith(entity_type)
    }


def get_prompt_template(model_alias: str, template_type: str = 'base') -> str:
    """Get prompt template for model."""
    is_chat = MODEL_IS_CHAT.get(model_alias, False)

    if template_type == 'steering':
        return PROMPT_TEMPLATES['steering']
    elif is_chat and template_type != 'base':
        return PROMPT_TEMPLATES['chat']
    else:
        return PROMPT_TEMPLATES['base']


def get_chat_template(model_alias: str) -> List[Dict[str, str]]:
    """Get chat template for model."""
    if 'gemma' in model_alias.lower():
        return CHAT_TEMPLATES['gemma']
    elif 'llama' in model_alias.lower():
        return CHAT_TEMPLATES['llama']
    else:
        return CHAT_TEMPLATES['gemma']  # Default