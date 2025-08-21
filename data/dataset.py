#!/usr/bin/env python3
"""
Generic Dataset Implementation for BMN
Supports multiple temporal action detection datasets
"""

import torch
import torch.utils.data as data
import json
import numpy as np
import os
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd

class TemporalActionDetectionDataset(data.Dataset):
    """
    Generic dataset class for temporal action detection
    Supports THUMOS14, ActivityNet, EPIC-Kitchens, and custom datasets
    """
    
    def __init__(self, 
                 config: Dict,
                 split: str = 'train',
                 temporal_scale: int = 100):
        """
        Initialize TAD dataset
        
        Args:
            config: Dataset configuration dictionary
            split: Dataset split ('train', 'val', 'test')
            temporal_scale: Number of temporal segments after rescaling
        """
        self.config = config
        self.split = split
        self.temporal_scale = temporal_scale
        
        # Dataset paths
        self.data_path = config['data_path']
        self.feature_path = config['feature_path']
        self.annotation_path = config['annotation_path']
        
        print(f"🔧 Initializing {config['dataset_name']} dataset:")
        print(f"   Split: {split}")
        print(f"   Temporal scale: {temporal_scale}")
        print(f"   Data path: {self.data_path}")
        
        # Load annotations and video info
        self.annotations = self._load_annotations()
        self.video_info = self._load_video_info()
        self.video_list = list(self.annotations.keys())
        
        print(f"✅ Loaded {len(self.video_list)} videos for {split} split")
        
        # Dataset-specific settings
        self.feature_fps = config.get('feature_fps', 25)
        self.max_duration = config.get('max_duration', 100)
        
    def _load_annotations(self) -> Dict:
        """Load annotation file"""
        ann_file = os.path.join(self.annotation_path, f'{self.split}.json')
        
        if not os.path.exists(ann_file):
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")
            
        with open(ann_file, 'r') as f:
            annotations = json.load(f)
            
        print(f"📄 Loaded annotations from {ann_file}")
        return annotations
    
    def _load_video_info(self) -> Dict:
        """Load video information (duration, fps, etc.)"""
        info_file = os.path.join(self.data_path, 'video_info.json')
        
        if os.path.exists(info_file):
            with open(info_file, 'r') as f:
                video_info = json.load(f)
            print(f"📄 Loaded video info from {info_file}")
        else:
            print("⚠️  No video info file found, using default values")
            video_info = {}
            
        return video_info
    
    def _load_features(self, video_name: str) -> torch.Tensor:
        """Load pre-extracted features for a video"""
        feature_file = os.path.join(self.feature_path, f'{video_name}.npy')
        
        if not os.path.exists(feature_file):
            raise FileNotFoundError(f"Feature file not found: {feature_file}")
        
        features = np.load(feature_file)
        
        # Convert to tensor and ensure correct format [T, D]
        if isinstance(features, np.ndarray):
            features = torch.FloatTensor(features)
        
        if len(features.shape) == 1:
            features = features.unsqueeze(0)
            
        return features
    
    def _generate_labels(self, video_name: str, feature_length: int) -> Dict[str, torch.Tensor]:
        """
        Generate training labels for BMN
        
        Args:
            video_name: Name of the video
            feature_length: Length of the feature sequence
            
        Returns:
            Dictionary containing all training labels
        """
        # Get video annotations
        video_annotations = self.annotations[video_name]
        duration = video_annotations.get('duration', feature_length / self.feature_fps)
        action_list = video_annotations.get('annotations', [])
        
        # Convert annotations to temporal indices
        temporal_annotations = []
        for action in action_list:
            start_time, end_time = action['segment']
            # Convert time to temporal indices
            start_idx = int(start_time / duration * self.temporal_scale)
            end_idx = int(end_time / duration * self.temporal_scale)
            
            # Ensure valid range
            start_idx = max(0, min(start_idx, self.temporal_scale - 1))
            end_idx = max(start_idx + 1, min(end_idx, self.temporal_scale))
            
            temporal_annotations.append((start_idx, end_idx))
        
        # Generate labels using the imported function
        return generate_bmn_labels(temporal_annotations, self.temporal_scale, self.max_duration)
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Get a single data sample"""
        video_name = self.video_list[index]
        
        # Load features
        features = self._load_features(video_name)
        original_length = features.shape[0]
        
        # Resize features to temporal_scale
        if original_length != self.temporal_scale:
            # Linear interpolation to resize features
            features = features.transpose(0, 1)  # [D, T]
            features = torch.nn.functional.interpolate(
                features.unsqueeze(0), 
                size=self.temporal_scale, 
                mode='linear', 
                align_corners=False
            ).squeeze(0).transpose(0, 1)  # [T, D]
        
        # Generate labels
        labels = self._generate_labels(video_name, original_length)
        
        return {
            'features': features.transpose(0, 1),  # [D, T] for BMN
            'start_labels': labels['start_labels'],
            'end_labels': labels['end_labels'],
            'bm_cls_labels': labels['bm_cls_labels'],
            'bm_reg_labels': labels['bm_reg_labels'],
            'video_name': video_name,
            'duration': self.annotations[video_name].get('duration', 
                                                        original_length / self.feature_fps)
        }
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.video_list)


def generate_bmn_labels(annotations: List[Tuple[int, int]], 
                       temporal_scale: int, 
                       max_duration: int) -> Dict[str, torch.Tensor]:
    """
    Generate training labels for BMN
    
    Args:
        annotations: List of (start_idx, end_idx) tuples
        temporal_scale: Number of temporal segments
        max_duration: Maximum action duration
        
    Returns:
        Dictionary with generated labels
    """
    # Initialize labels
    start_labels = torch.zeros(1, temporal_scale)
    end_labels = torch.zeros(1, temporal_scale)
    bm_cls_labels = torch.zeros(1, max_duration, temporal_scale)
    bm_reg_labels = torch.zeros(1, max_duration, temporal_scale)
    
    # Generate TEM labels (boundary labels)
    for start_idx, end_idx in annotations:
        duration = end_idx - start_idx
        
        # Start and end regions (using IoR - Intersection over Region)
        # 10% of duration on each side as in the BMN paper
        start_region_size = max(1, int(0.1 * duration))
        end_region_size = max(1, int(0.1 * duration))
        
        # Start region
        start_region_begin = max(0, start_idx - start_region_size)
        start_region_end = min(temporal_scale, start_idx + start_region_size)
        
        for t in range(start_region_begin, start_region_end):
            if t < temporal_scale:
                # Calculate IoR (Intersection over Region)
                overlap = min(t + 1, start_idx + start_region_size) - max(t, start_idx - start_region_size)
                union = 2 * start_region_size
                ior = max(0, overlap / union) if union > 0 else 0
                start_labels[0, t] = max(start_labels[0, t], ior)
        
        # End region
        end_region_begin = max(0, end_idx - end_region_size)
        end_region_end = min(temporal_scale, end_idx + end_region_size)
        
        for t in range(end_region_begin, end_region_end):
            if t < temporal_scale:
                # Calculate IoR for end region
                overlap = min(t + 1, end_idx + end_region_size) - max(t, end_idx - end_region_size)
                union = 2 * end_region_size
                ior = max(0, overlap / union) if union > 0 else 0
                end_labels[0, t] = max(end_labels[0, t], ior)
    
    # Generate PEM labels (BM labels)
    for duration in range(1, max_duration):
        for start_idx in range(temporal_scale - duration):
            end_idx = start_idx + duration
            
            if end_idx < temporal_scale:
                # Calculate IoU with all ground truth actions
                max_iou = 0.0
                for gt_start, gt_end in annotations:
                    # Calculate IoU
                    intersection = max(0, min(end_idx, gt_end) - max(start_idx, gt_start))
                    union = max(end_idx, gt_end) - min(start_idx, gt_start)
                    
                    if union > 0:
                        iou = intersection / union
                        max_iou = max(max_iou, iou)
                
                bm_cls_labels[0, duration, start_idx] = max_iou
                bm_reg_labels[0, duration, start_idx] = max_iou
    
    return {
        'start_labels': start_labels,
        'end_labels': end_labels,
        'bm_cls_labels': bm_cls_labels,
        'bm_reg_labels': bm_reg_labels
    }


class THUMOS14Dataset(TemporalActionDetectionDataset):
    """THUMOS14 specific dataset implementation"""
    
    def __init__(self, split: str = 'train', temporal_scale: int = 100):
        config = {
            'dataset_name': 'THUMOS14',
            'data_path': './data/thumos14',
            'feature_path': './data/thumos14/features',
            'annotation_path': './data/thumos14/annotations',
            'feature_fps': 25,
            'max_duration': 64  # 64 for THUMOS14 as per paper
        }
        super().__init__(config, split, temporal_scale)


class ActivityNetDataset(TemporalActionDetectionDataset):
    """ActivityNet specific dataset implementation"""
    
    def __init__(self, split: str = 'train', temporal_scale: int = 100):
        config = {
            'dataset_name': 'ActivityNet-1.3',
            'data_path': './data/activitynet',
            'feature_path': './data/activitynet/features',
            'annotation_path': './data/activitynet/annotations',
            'feature_fps': 25,
            'max_duration': 100  # 100 for ActivityNet as per paper
        }
        super().__init__(config, split, temporal_scale)


class EPICKitchensDataset(TemporalActionDetectionDataset):
    """EPIC-Kitchens specific dataset implementation"""
    
    def __init__(self, split: str = 'train', temporal_scale: int = 100):
        config = {
            'dataset_name': 'EPIC-Kitchens-100',
            'data_path': './data/epic_kitchens',
            'feature_path': './data/epic_kitchens/features',
            'annotation_path': './data/epic_kitchens/annotations',
            'feature_fps': 30,
            'max_duration': 64
        }
        super().__init__(config, split, temporal_scale)


def create_dataset(dataset_name: str, split: str = 'train', temporal_scale: int = 100):
    """
    Factory function to create datasets
    
    Args:
        dataset_name: Name of the dataset ('thumos14', 'activitynet', 'epic_kitchens')
        split: Dataset split
        temporal_scale: Temporal scale for features
        
    Returns:
        Dataset instance
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name == 'thumos14':
        return THUMOS14Dataset(split, temporal_scale)
    elif dataset_name == 'activitynet':
        return ActivityNetDataset(split, temporal_scale)
    elif dataset_name == 'epic_kitchens':
        return EPICKitchensDataset(split, temporal_scale)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# Test function for dataset
def test_dataset():
    """Test dataset loading and label generation"""
    print("🧪 Testing BMN Dataset...")
    
    # Create a dummy dataset for testing
    config = {
        'dataset_name': 'test_dataset',
        'data_path': './test_data',
        'feature_path': './test_data/features',
        'annotation_path': './test_data/annotations',
        'feature_fps': 25,
        'max_duration': 64
    }
    
    # Test label generation
    annotations = [(10, 30), (50, 80)]  # Two actions
    labels = generate_bmn_labels(annotations, temporal_scale=100, max_duration=64)
    
    print(f"   Start labels shape: {labels['start_labels'].shape}")
    print(f"   End labels shape: {labels['end_labels'].shape}")
    print(f"   BM cls labels shape: {labels['bm_cls_labels'].shape}")
    print(f"   BM reg labels shape: {labels['bm_reg_labels'].shape}")
    
    # Check if labels have expected properties
    assert labels['start_labels'].sum() > 0, "Start labels should have positive values"
    assert labels['end_labels'].sum() > 0, "End labels should have positive values"
    assert labels['bm_cls_labels'].sum() > 0, "BM cls labels should have positive values"
    
    print("✅ Dataset test passed!")


if __name__ == "__main__":
    test_dataset()
