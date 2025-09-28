"""LLM factory with caching for efficient client reuse.

This module implements the factory pattern for creating LLM instances,
following LangChain/LangGraph best practices:
- Reuse model clients (they're stateless Runnables)
- Cache configuration reads
- Avoid environment variable mutations
- Support dependency injection for testing
"""
from functools import lru_cache
from typing import Dict, Any, Optional
import os
import yaml
import logging
from pathlib import Path
from pydantic import SecretStr

# Import LLM classes
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


def resolve_config_path(filename="llm_config.yaml", explicit_dir=None):
    """Find config file using search hierarchy.

    Args:
        filename: Config file name (e.g., "llm_config.yaml", "default.yaml")
        explicit_dir: Explicit directory to search first

    Returns:
        Path to config file as string
    """
    search_dirs = []

    # 1. Explicit directory
    if explicit_dir:
        search_dirs.append(Path(explicit_dir))

    # 2. Environment variable
    if env_dir := os.environ.get('CZ_AGENT_CONFIG_DIR'):
        search_dirs.append(Path(env_dir))

    # 3. Current working directory
    search_dirs.append(Path.cwd() / 'profiles')

    # 4. Package root (for development and fallback)
    package_root = Path(__file__).parent.parent
    search_dirs.append(package_root / 'profiles')

    for dir_path in search_dirs:
        config_file = dir_path / filename
        if config_file.exists():
            logger.debug(f"Found config file at: {config_file}")
            return str(config_file)

    # Return package default path (even if doesn't exist, for better error messages)
    default_path = package_root / 'profiles' / filename
    logger.debug(f"Config file not found in search paths, using default: {default_path}")
    return str(default_path)


@lru_cache(maxsize=1)
def load_config(config_path: str = "profiles/llm_config.yaml") -> Dict[str, Any]:
    """Load and cache configuration from YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Configuration dictionary, empty dict if loading fails
    """
    try:
        # Resolve the config path using our search hierarchy
        resolved_path = resolve_config_path(Path(config_path).name)
        config_file = Path(resolved_path)

        if not config_file.exists():
            logger.warning(f"Config file not found: {resolved_path}")
            return {}

        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
            return config or {}
    except (yaml.YAMLError, IOError) as e:
        logger.warning(f"Failed to load config from {config_path}: {e}")
        return {}


def resolve_env_var(value: str) -> str:
    """Resolve environment variable references like ${ENV_VAR}.
    
    This function resolves environment variables without mutating os.environ,
    following best practices for side-effect-free operations.
    
    Args:
        value: String that may contain environment variable reference
        
    Returns:
        Resolved string value
    """
    if not value:
        return ""
        
    if value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]  # Remove ${ and }
        resolved = os.getenv(env_var, "")
        if not resolved:
            logger.debug(f"Environment variable {env_var} not found")
        return resolved
    
    return value


@lru_cache(maxsize=4)  # Cache up to 4 different provider/config combinations
def get_llm(provider: str = "gemini", config_path: str = "profiles/llm_config.yaml") -> Optional[Any]:
    """Get or create a cached LLM instance for the given provider.
    
    This ensures only one LLM client per provider/config combination,
    avoiding multiple API connections for the same configuration.
    
    Args:
        provider: LLM provider name (gemini, deepseek, local)
        config_path: Path to configuration file
        
    Returns:
        LLM instance or None if creation fails
    """
    config = load_config(config_path)
    providers_config = config.get("providers", {})
    provider_config = providers_config.get(provider, {})
    
    if not provider_config:
        logger.warning(f"No configuration found for provider: {provider}")
        return None
    
    # Resolve API key without mutating environment
    api_key = resolve_env_var(provider_config.get("api_key", ""))
    
    try:
        if provider == "gemini":
            if not api_key:
                logger.warning(f"No API key found for provider {provider}")
                return None
                
            return ChatGoogleGenerativeAI(
                google_api_key=SecretStr(api_key),  # Wrap with SecretStr
                model=provider_config.get("model", "gemini-1.5-flash"),
                temperature=provider_config.get("temperature", 0.7)
            )
            
        elif provider == "deepseek":
            if not api_key:
                logger.warning(f"No API key found for provider {provider}")
                return None
                
            return ChatOpenAI(
                api_key=SecretStr(api_key),  # Wrap with SecretStr
                base_url=provider_config.get("base_url", "https://api.deepseek.com/v1"),
                model=provider_config.get("model", "deepseek-chat"),
                temperature=provider_config.get("temperature", 0.7)
            )
            
        elif provider == "local":
            return ChatOpenAI(
                api_key=SecretStr("not-needed"),  # Wrap with SecretStr
                base_url=provider_config.get("base_url", "http://localhost:11434/v1"),
                model=provider_config.get("model", "llama3.1:8b"),
                temperature=provider_config.get("temperature", 0.7)
            )
            
        else:
            logger.warning(f"Unknown provider: {provider}")
            return None
            
    except Exception as e:
        logger.error(f"Error creating LLM for provider {provider}: {e}")
        return None


