#!/usr/bin/env python3
"""
BMN: Boundary-Matching Network for Temporal Action Proposal Generation
Based on the paper: https://arxiv.org/abs/1907.09702
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import numpy as np
from typing import Dict, List, Tuple, Optional

class BMN(nn.Module):
    """
    Boundary-Matching Network for Temporal Action Proposal Generation
    
    The BMN model consists of three main components:
    1. Base Module: Feature processing backbone
    2. TEM (Temporal Evaluation Module): Boundary probability prediction  
    3. PEM (Proposal Evaluation Module): BM confidence map generation
    """
    
    def __init__(self,
                 input_dim: int = 512,
                 hidden_dim: int = 256,
                 max_duration: int = 100,
                 num_sample_points: int = 32,
                 dropout: float = 0.1,
                 temporal_scale: int = 100):
        super(BMN, self).__init__()
        
        # Store configuration for model saving/loading
        self.config = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'max_duration': max_duration,
            'num_sample_points': num_sample_points,
            'dropout': dropout,
            'temporal_scale': temporal_scale
        }
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_duration = max_duration
        self.num_sample_points = num_sample_points
        self.temporal_scale = temporal_scale
        
        print(f"🔧 Initializing BMN:")
        print(f"   Input dim: {input_dim}")
        print(f"   Hidden dim: {hidden_dim}")
        print(f"   Max duration: {max_duration}")
        print(f"   Sample points: {num_sample_points}")
        print(f"   Temporal scale: {temporal_scale}")
        
        # Base Module: Feature processing
        self.base_module = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # TEM: Temporal Evaluation Module
        self.tem_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Start and End boundary prediction heads
        self.start_head = nn.Conv1d(hidden_dim, 1, kernel_size=3, padding=1)
        self.end_head = nn.Conv1d(hidden_dim, 1, kernel_size=3, padding=1)
        
        # Import BM layer
        from .boundary_matching import BoundaryMatchingLayer
        
        # PEM: Proposal Evaluation Module with BM Layer
        self.bm_layer = BoundaryMatchingLayer(
            hidden_dim, 
            num_sample_points, 
            max_duration,
            temporal_scale
        )
        
        # BM confidence prediction
        self.bm_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )
        
        # Two heads: classification confidence and regression confidence
        self.confidence_head = nn.Conv2d(hidden_dim, 2, kernel_size=1)
        
        self._init_weights()
        print("✅ BMN initialized successfully!")
    
    def _init_weights(self):
        """Initialize network weights properly"""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass of BMN
        
        Args:
            x: Input features [B, C, T] where C=input_dim, T=temporal_scale
            
        Returns:
            Dictionary containing:
            - start_probs: [B, 1, T] - Start boundary probabilities
            - end_probs: [B, 1, T] - End boundary probabilities  
            - bm_confidence_map: [B, 2, D, T] - BM confidence map
        """
        batch_size, _, seq_len = x.shape
        
        # Ensure input has correct temporal dimension
        if seq_len != self.temporal_scale:
            x = F.interpolate(x, size=self.temporal_scale, mode='linear', align_corners=False)
        
        # Base Module: Feature processing
        base_features = self.base_module(x)  # [B, hidden_dim, T]
        
        # TEM: Temporal Evaluation Module
        tem_features = self.tem_conv(base_features)  # [B, hidden_dim, T]
        
        # Boundary probability prediction
        start_probs = torch.sigmoid(self.start_head(tem_features))  # [B, 1, T]
        end_probs = torch.sigmoid(self.end_head(tem_features))      # [B, 1, T]
        
        # PEM: Proposal Evaluation Module
        # Generate BM feature map using BM Layer
        bm_feature_map = self.bm_layer(base_features)  # [B, hidden_dim, D, T]
        
        # Process BM features
        bm_processed = self.bm_conv(bm_feature_map)  # [B, hidden_dim, D, T]
        
        # Generate BM confidence map
        bm_confidence_map = self.confidence_head(bm_processed)  # [B, 2, D, T]
        
        return {
            'start_probs': start_probs,
            'end_probs': end_probs,
            'bm_confidence_map': bm_confidence_map,
            'base_features': base_features
        }
    
    def save_model(self, save_path: str, epoch: Optional[int] = None, 
                   optimizer: Optional[torch.optim.Optimizer] = None, 
                   loss: Optional[float] = None):
        """Save model with proper state dict handling"""
        save_dict = {
            'model_state_dict': self.state_dict(),
            'model_config': self.config,
            'architecture': 'BMN'
        }
        
        if epoch is not None:
            save_dict['epoch'] = epoch
        if optimizer is not None:
            save_dict['optimizer_state_dict'] = optimizer.state_dict()
        if loss is not None:
            save_dict['loss'] = loss
            
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(save_dict, save_path)
        print(f"✅ BMN model saved to {save_path}")
        
        # Save config as JSON for easy inspection
        config_path = save_path.replace('.pth', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"📄 Config saved to {config_path}")
    
    @classmethod
    def load_model(cls, load_path: str, device: str = 'cpu'):
        """Load model from saved checkpoint"""
        checkpoint = torch.load(load_path, map_location=device)
        model = cls(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model, {
            'epoch': checkpoint.get('epoch', None),
            'loss': checkpoint.get('loss', None),
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None)
        }
    
    def get_model_info(self) -> Dict:
        """Get model information for debugging"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'config': self.config,
            'state_dict_keys': list(self.state_dict().keys())
        }
