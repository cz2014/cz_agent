#!/usr/bin/env python3
"""
Simple LLM connection test for cz_agent.

This test loads the LLM configuration and sends a basic test message
to verify the API connection is working properly.
"""

import os
import sys
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

# Add the project root to the path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


class LLMConnectionTester:
    """Test class for LLM API connections."""
    
    def __init__(self, config_path: str = "profiles/llm_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Error: Config file {self.config_path} not found")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to load config: {e}")
            sys.exit(1)
    
    def _expand_env_var(self, value: str) -> Optional[str]:
        """Expand environment variables in config values."""
        if value and value.startswith("${") and value.endswith("}"):
            env_var = value[2:-1]  # Remove ${ and }
            return os.getenv(env_var)
        return value
    
    def _init_llm(self, provider: str):
        """Initialize LLM based on provider."""
        providers_config = self.config.get("providers", {})
        provider_config = providers_config.get(provider, {})
        
        if not provider_config:
            raise ValueError(f"Provider '{provider}' not found in configuration")
        
        # Expand environment variables in API key
        api_key = self._expand_env_var(provider_config.get("api_key", ""))
        
        if provider == "gemini":
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable not set")
            # Set environment variable for ChatGoogleGenerativeAI
            os.environ["GOOGLE_API_KEY"] = api_key
            return ChatGoogleGenerativeAI(
                model=provider_config.get("model", "gemini-1.5-flash"),
                temperature=provider_config.get("temperature", 0.7)
            )
        elif provider == "deepseek":
            if not api_key:
                raise ValueError("DEEPSEEK_API_KEY environment variable not set")
            # Set environment variable for ChatOpenAI to use
            os.environ["OPENAI_API_KEY"] = api_key
            return ChatOpenAI(
                base_url=provider_config.get("base_url", "https://api.deepseek.com/v1"),
                model=provider_config.get("model", "deepseek-chat"),
                temperature=provider_config.get("temperature", 0.7)
            )
        elif provider == "local":
            # Ollama doesn't require real API key, set dummy env var
            os.environ["OPENAI_API_KEY"] = "not-needed"
            return ChatOpenAI(
                base_url=provider_config.get("base_url", "http://localhost:11434/v1"),
                model=provider_config.get("model", "llama3.1:8b"),
                temperature=provider_config.get("temperature", 0.7)
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def test_connection(self, provider: Optional[str] = None) -> None:
        """Test connection to specified provider or default."""
        if not provider:
            provider = self.config.get("default_provider", "gemini")
        
        print(f"Testing LLM connection with provider: {provider}")
        print("-" * 50)
        
        try:
            # Initialize LLM
            llm = self._init_llm(provider)
            print(f"✓ LLM initialized successfully")
            
            # Send test message
            test_message = "Hello, what is your model?"
            print(f"Sending message: {test_message}")
            
            # Create message and get response
            message = HumanMessage(content=test_message)
            response = llm.invoke([message])
            
            # Print response
            print(f"\nResponse received:")
            print(f"Content: {response.content}")
            print(f"\n✓ Test completed successfully!")
            
        except Exception as e:
            print(f"✗ Test failed: {e}")
            return False
        
        return True


def test_llm_connection():
    """Pytest test function for LLM connection."""
    # Change to project root directory
    os.chdir(project_root)
    
    # Create tester instance
    tester = LLMConnectionTester()
    
    # Edit this provider string to test different models: "gemini", "deepseek", "local"
    provider = "gemini"
    
    # Run test and assert success
    success = tester.test_connection(provider)
    assert success, "LLM connection test failed"
