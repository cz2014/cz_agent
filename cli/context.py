"""
Context management for CLI sessions.
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class CLIContext:
    """Manage CLI session context and configuration."""
    
    def __init__(self, workspace: str = "./workspace", session_id: Optional[str] = None):
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id or self._generate_session_id()
        self.config: Dict[str, Any] = {}
        self.load_config()
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"session_{timestamp}"
    
    def load_config(self) -> None:
        """Load configuration from default locations."""
        # Default configuration
        self.config = {
            "llm_provider": "gemini",
            "workspace": str(self.workspace),
            "auto_save": True,
            "verbose": False,
            "profiles_dir": "profiles",
            "llm_config_path": "profiles/llm_config.yaml"
        }
        
        # Try to load from environment variables
        env_overrides = {
            "GOOGLE_API_KEY": "google_api_key",
            "DEEPSEEK_API_KEY": "deepseek_api_key",
            "CZ_AGENT_WORKSPACE": "workspace",
            "CZ_AGENT_LLM_PROVIDER": "llm_provider"
        }
        
        for env_var, config_key in env_overrides.items():
            value = os.getenv(env_var)
            if value:
                self.config[config_key] = value
        
        # Try to load from config file
        config_file = Path("cz_agent_config.json")
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    file_config = json.load(f)
                self.config.update(file_config)
            except Exception as e:
                print(f"Warning: Failed to load config file: {e}")
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        config_file = Path("cz_agent_config.json")
        try:
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save config file: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self.config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value."""
        self.config[key] = value
        if self.config.get("auto_save", True):
            self.save_config()
    
    def setup_workspace(self) -> bool:
        """Setup workspace directories."""
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            
            # Create standard subdirectories
            subdirs = ["inputs", "outputs", "scripts", "figures", "manifests", "profiles"]
            for subdir in subdirs:
                (self.workspace / subdir).mkdir(exist_ok=True)
            
            return True
        except Exception as e:
            print(f"Error setting up workspace: {e}")
            return False
    
    def get_workspace_path(self, subpath: str = "") -> Path:
        """Get path within workspace."""
        if subpath:
            return self.workspace / subpath
        return self.workspace
    
    def is_llm_configured(self, provider: Optional[str] = None) -> bool:
        """Check if LLM provider is configured."""
        provider = provider or self.get("llm_provider", "gemini")
        
        if provider == "gemini":
            return bool(self.get("google_api_key") or os.getenv("GOOGLE_API_KEY"))
        elif provider == "deepseek":
            return bool(self.get("deepseek_api_key") or os.getenv("DEEPSEEK_API_KEY"))
        elif provider == "local":
            return True  # Local models don't need API keys
        
        return False
    
    def get_llm_config_path(self) -> Optional[str]:
        """Get path to LLM configuration file."""
        llm_config_path = self.get("llm_config_path", "profiles/llm_config.yaml")
        
        # Try relative to workspace first
        workspace_config = self.workspace / llm_config_path
        if workspace_config.exists():
            return str(workspace_config)
        
        # Try absolute path
        if Path(llm_config_path).exists():
            return llm_config_path
        
        return None
    
    def print_status(self) -> None:
        """Print current context status."""
        print(f"Session ID: {self.session_id}")
        print(f"Workspace: {self.workspace}")
        print(f"LLM Provider: {self.get('llm_provider')}")
        print(f"LLM Configured: {self.is_llm_configured()}")
        
        config_path = self.get_llm_config_path()
        print(f"LLM Config: {'Found' if config_path else 'Not found'}")


def create_context(
    workspace: Optional[str] = None,
    session_id: Optional[str] = None,
    **kwargs
) -> CLIContext:
    """Create and setup CLI context."""
    workspace = workspace or os.getenv("CZ_AGENT_WORKSPACE", "./workspace")
    context = CLIContext(workspace, session_id)
    
    # Apply any additional configuration
    for key, value in kwargs.items():
        context.set(key, value)
    
    # Setup workspace
    context.setup_workspace()
    
    return context