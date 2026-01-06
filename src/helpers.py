import yaml

_config_cache = None

def _load_config_file():
    """Load and cache the config file."""
    global _config_cache
    if _config_cache is None:
        try:
            with open('config.yaml', 'r') as file:
                _config_cache = yaml.safe_load(file)
        except FileNotFoundError:
            raise FileNotFoundError("config.yaml file not found")
    return _config_cache

def load_config(path: str):
    """
    Load a value from config.yaml using dot notation for nested keys.

    Args:
        path: Dot-separated path to the config value (e.g., "llm.base_url")

    Returns:
        The value at the specified path.

    Raises:
        FileNotFoundError: If config.yaml is not found.
        KeyError: If the specified path is not in the config file.

    Examples:
        load_config("llm.model")           -> "deepseek-r1:latest"
        load_config("embedding.dimension") -> 1024
        load_config("reranker.enabled")    -> True
    """
    config = _load_config_file()

    keys = path.split('.')
    value = config

    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Key '{path}' not found in config.yaml")
        value = value[key]

    return value

def reload_config():
    """Force reload of config file (useful for testing)."""
    global _config_cache
    _config_cache = None
    return _load_config_file()
