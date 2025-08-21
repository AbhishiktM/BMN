#!/usr/bin/env python3
"""
Configuration system for BMN
Supports different datasets and experimental settings
"""

from typing import Dict, Any
import os

class BMNConfig:
    """Base configuration class for BMN"""
    
    def __init__(self):
        # Model configuration
        self.model = {
            'input_dim': 512,
            'hidden_dim': 256,
            'max_duration': 100,
            'num_sample_points': 32,
            'dropout': 0.1,
            'temporal_scale': 100
        }
        
        # Training configuration
        self.training = {
            'batch_size': 16,
            'learning_rate': 1e-4,
            'num_epochs': 50,
            'weight_decay': 1e-4,
            'warmup_epochs': 5,
            'save_interval': 5,
            'log_interval': 10
        }
        
        # Loss configuration
        self.loss = {
            'tem_loss_weight': 1.0,
            'pem_cls_weight': 1.0,
            'pem_reg_weight': 10.0
        }
        
        # Dataset configuration
        self.dataset = {
            'name': 'thumos14',
            'temporal_scale': 100,
            'feature_fps': 25
        }
        
        # Paths
        self.paths = {
            'data_root': './data',
            'output_root': './experiments',
            'checkpoint_dir': './checkpoints',
            'log_dir': './logs'
        }
        
        # Device configuration
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.num_workers = 4
        self.pin_memory = True
        
    def update(self, config_dict: Dict[str, Any]):
        """Update configuration with new values"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                if isinstance(getattr(self, key), dict) and isinstance(value, dict):
                    getattr(self, key).update(value)
                else:
                    setattr(self, key, value)
            else:
                setattr(self, key, value)
    
    def save(self, save_path: str):
        """Save configuration to file"""
        import json
        config_dict = {}
        for attr in dir(self):
            if not attr.startswith('_') and not callable(getattr(self, attr)):
                config_dict[attr] = getattr(self, attr)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"💾 Configuration saved to {save_path}")
    
    def load(self, load_path: str):
        """Load configuration from file"""
        import json
        with open(load_path, 'r') as f:
            config_dict = json.load(f)
        
        self.update(config_dict)
        print(f"📄 Configuration loaded from {load_path}")


class THUMOS14Config(BMNConfig):
    """Configuration for THUMOS14 dataset"""
    
    def __init__(self):
        super().__init__()
        
        self.dataset.update({
            'name': 'thumos14',
            'temporal_scale': 100,
            'feature_fps': 25
        })
        
        self.model.update({
            'max_duration': 64,  # 64 for THUMOS14
            'temporal_scale': 100
        })
        
        self.training.update({
            'batch_size': 16,
            'num_epochs': 50,
            'learning_rate': 1e-3
        })


class ActivityNetConfig(BMNConfig):
    """Configuration for ActivityNet dataset"""
    
    def __init__(self):
        super().__init__()
        
        self.dataset.update({
            'name': 'activitynet',
            'temporal_scale': 100,
            'feature_fps': 25
        })
        
        self.model.update({
            'max_duration': 100,  # 100 for ActivityNet
            'temporal_scale': 100
        })
        
        self.training.update({
            'batch_size': 16,
            'num_epochs': 30,
            'learning_rate': 1e-4
        })


class EPICKitchensConfig(BMNConfig):
    """Configuration for EPIC-Kitchens dataset"""
    
    def __init__(self):
        super().__init__()
        
        self.dataset.update({
            'name': 'epic_kitchens',
            'temporal_scale': 100,
            'feature_fps': 30
        })
        
        self.model.update({
            'max_duration': 64,
            'temporal_scale': 100
        })
        
        self.training.update({
            'batch_size': 8,  # Smaller batch for longer videos
            'num_epochs': 40,
            'learning_rate': 1e-4
        })


def get_config(dataset_name: str) -> BMNConfig:
    """
    Factory function to get configuration for specific dataset
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Configuration instance
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name == 'thumos14':
        return THUMOS14Config()
    elif dataset_name == 'activitynet':
        return ActivityNetConfig()
    elif dataset_name == 'epic_kitchens':
        return EPICKitchensConfig()
    else:
        return BMNConfig()  # Default configuration


# Import torch for device detection
try:
    import torch
except ImportError:
    print("⚠️  PyTorch not found. Please install PyTorch to use BMN.")
