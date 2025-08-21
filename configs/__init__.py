#!/usr/bin/env python3
"""
Configuration management for BMN
"""

from .bmn_config import get_config, BMNConfig, THUMOS14Config, ActivityNetConfig, EPICKitchensConfig

__all__ = ['get_config', 'BMNConfig', 'THUMOS14Config', 'ActivityNetConfig', 'EPICKitchensConfig']

def validate_config(config):
    """Validate configuration parameters"""
    required_keys = ['model', 'training', 'loss', 'dataset']
    
    for key in required_keys:
        if not hasattr(config, key):
            raise ValueError(f"Missing required configuration section: {key}")
    
    # Validate model config
    model_required = ['input_dim', 'hidden_dim', 'max_duration', 'temporal_scale']
    for key in model_required:
        if key not in config.model:
            raise ValueError(f"Missing required model parameter: {key}")
    
    print("✅ Configuration validation passed")
    return True
