#!/usr/bin/env python3
"""
BMN Loss Functions
Implements the multi-task loss function for BMN training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class BMNLoss(nn.Module):
    """
    Multi-task loss function for BMN
    
    Components:
    1. TEM Loss: Binary classification loss for boundary detection
    2. PEM Loss: Classification + Regression loss for BM confidence map
    """
    
    def __init__(self, 
                 tem_loss_weight: float = 1.0,
                 pem_cls_weight: float = 1.0,
                 pem_reg_weight: float = 10.0,
                 temporal_scale: int = 100):
        super(BMNLoss, self).__init__()
        
        self.tem_loss_weight = tem_loss_weight
        self.pem_cls_weight = pem_cls_weight
        self.pem_reg_weight = pem_reg_weight
        self.temporal_scale = temporal_scale
        
        print(f"🔧 BMN Loss initialized:")
        print(f"   TEM weight: {tem_loss_weight}")
        print(f"   PEM cls weight: {pem_cls_weight}")
        print(f"   PEM reg weight: {pem_reg_weight}")
        print(f"   Temporal scale: {temporal_scale}")
        
        # Loss functions
        self.boundary_loss = self._weighted_binary_logistic_loss
        self.bm_cls_loss = nn.BCELoss()
        self.bm_reg_loss = nn.MSELoss()
    
    def _weighted_binary_logistic_loss(self, pred, target):
        """
        Weighted binary logistic regression loss as described in BMN paper
        """
        # Calculate positive and negative sample counts
        positive_mask = target > 0.5
        negative_mask = target <= 0.5
        
        num_positive = positive_mask.sum().float()
        num_negative = negative_mask.sum().float()
        total_samples = num_positive + num_negative
        
        # Calculate weights to balance positive and negative samples
        if num_positive > 0:
            positive_weight = total_samples / (2.0 * num_positive)
        else:
            positive_weight = 0.0
            
        if num_negative > 0:
            negative_weight = total_samples / (2.0 * num_negative)
        else:
            negative_weight = 0.0
        
        # Apply weighted binary cross entropy
        loss = -(positive_weight * positive_mask.float() * target * torch.log(pred + 1e-8) +
                negative_weight * negative_mask.float() * (1 - target) * torch.log(1 - pred + 1e-8))
        
        return loss.mean()
    
    def forward(self, predictions: dict, targets: dict) -> dict:
        """
        Calculate BMN loss
        
        Args:
            predictions: Model predictions containing:
                - start_probs: [B, 1, T]
                - end_probs: [B, 1, T]
                - bm_confidence_map: [B, 2, D, T]
            targets: Ground truth containing:
                - start_labels: [B, 1, T]
                - end_labels: [B, 1, T]
                - bm_cls_labels: [B, 1, D, T]
                - bm_reg_labels: [B, 1, D, T]
        
        Returns:
            Dictionary with loss components
        """
        device = predictions['start_probs'].device
        
        # TEM Loss: Boundary detection loss
        start_loss = self.boundary_loss(
            predictions['start_probs'].squeeze(1), 
            targets['start_labels'].squeeze(1)
        )
        
        end_loss = self.boundary_loss(
            predictions['end_probs'].squeeze(1), 
            targets['end_labels'].squeeze(1)
        )
        
        tem_loss = start_loss + end_loss
        
        # PEM Loss: BM confidence map loss
        bm_cls_pred = predictions['bm_confidence_map'][:, 0:1, :, :]  # [B, 1, D, T]
        bm_reg_pred = predictions['bm_confidence_map'][:, 1:2, :, :]  # [B, 1, D, T]
        
        # Classification loss for interaction confidence
        pem_cls_loss = self.bm_cls_loss(
            torch.sigmoid(bm_cls_pred),
            targets['bm_cls_labels']
        )
        
        # Regression loss (only on positive samples)
        positive_mask = targets['bm_cls_labels'] > 0.6
        
        if positive_mask.sum() > 0:
            pem_reg_loss = self.bm_reg_loss(
                bm_reg_pred[positive_mask],
                targets['bm_reg_labels'][positive_mask]
            )
        else:
            pem_reg_loss = torch.tensor(0.0, device=device)
        
        # Total loss
        total_loss = (
            self.tem_loss_weight * tem_loss +
            self.pem_cls_weight * pem_cls_loss +
            self.pem_reg_weight * pem_reg_loss
        )
        
        return {
            'total_loss': total_loss,
            'tem_loss': tem_loss,
            'start_loss': start_loss,
            'end_loss': end_loss,
            'pem_cls_loss': pem_cls_loss,
            'pem_reg_loss': pem_reg_loss
        }

def generate_labels(annotations, temporal_scale, max_duration):
    """
    Generate training labels for BMN
    
    Args:
        annotations: List of action annotations [(start, end), ...]
        temporal_scale: Number of temporal locations
        max_duration: Maximum action duration
    
    Returns:
        Dictionary with generated labels
    """
    # Initialize labels
    start_labels = torch.zeros(temporal_scale)
    end_labels = torch.zeros(temporal_scale)
    bm_cls_labels = torch.zeros(max_duration, temporal_scale)
    bm_reg_labels = torch.zeros(max_duration, temporal_scale)
    
    # Generate TEM labels (boundary labels)
    for start_time, end_time in annotations:
        duration = end_time - start_time
        
        # Start and end regions (10% of duration on each side)
        start_region = max(0, int(start_time - 0.1 * duration))
        start_region_end = min(temporal_scale, int(start_time + 0.1 * duration))
        
        end_region = max(0, int(end_time - 0.1 * duration))
        end_region_end = min(temporal_scale, int(end_time + 0.1 * duration))
        
        # Set start and end labels
        for t in range(start_region, start_region_end):
            if t < temporal_scale:
                # Calculate IoR (Intersection over Region)
                overlap = min(t + 1, start_time + 0.1 * duration) - max(t, start_time - 0.1 * duration)
                union = 0.2 * duration  # Total region size
                ior = max(0, overlap / union) if union > 0 else 0
                start_labels[t] = max(start_labels[t], ior)
        
        for t in range(end_region, end_region_end):
            if t < temporal_scale:
                # Calculate IoR for end region
                overlap = min(t + 1, end_time + 0.1 * duration) - max(t, end_time - 0.1 * duration)
                union = 0.2 * duration
                ior = max(0, overlap / union) if union > 0 else 0
                end_labels[t] = max(end_labels[t], ior)
    
    # Generate PEM labels (BM labels)
    for duration in range(1, max_duration):
        for start_idx in range(temporal_scale - duration):
            end_idx = start_idx + duration
            
            if end_idx < temporal_scale:
                # Calculate IoU with all ground truth actions
                max_iou = 0.0
                for gt_start, gt_end in annotations:
                    # Convert to temporal indices
                    gt_start_idx = int(gt_start)
                    gt_end_idx = int(gt_end)
                    
                    # Calculate IoU
                    intersection = max(0, min(end_idx, gt_end_idx) - max(start_idx, gt_start_idx))
                    union = max(end_idx, gt_end_idx) - min(start_idx, gt_start_idx)
                    
                    if union > 0:
                        iou = intersection / union
                        max_iou = max(max_iou, iou)
                
                bm_cls_labels[duration, start_idx] = max_iou
                bm_reg_labels[duration, start_idx] = max_iou
    
    return {
        'start_labels': start_labels.unsqueeze(0),  # Add batch dimension
        'end_labels': end_labels.unsqueeze(0),
        'bm_cls_labels': bm_cls_labels.unsqueeze(0),
        'bm_reg_labels': bm_reg_labels.unsqueeze(0)
    }
