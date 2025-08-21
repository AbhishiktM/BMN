#!/usr/bin/env python3
"""
Model utilities for BMN
Includes model checkpoint management and analysis tools
"""

import torch
import os
import json
from typing import Dict, Optional

def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }

def save_checkpoint(model, optimizer, epoch, loss, save_path, config=None):
    """Save model checkpoint with metadata"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'model_config': getattr(model, 'config', None)
    }
    
    if config:
        checkpoint['training_config'] = config
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    print(f"✅ Checkpoint saved to {save_path}")

def load_checkpoint(checkpoint_path, model, optimizer=None, device='cpu'):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'loss': checkpoint.get('loss', 0.0),
        'model_config': checkpoint.get('model_config', None)
    }

def get_model_summary(model, input_shape):
    """Get model architecture summary"""
    from torchsummary import summary
    return summary(model, input_shape)
