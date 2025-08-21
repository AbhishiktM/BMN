#!/usr/bin/env python3
"""
Inference script for BMN
Handles model loading and video prediction
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
import json
from typing import Dict, List, Optional, Tuple
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bmn.bmn_model import BMN
from utils.post_processing import decode_proposals

class BMNInference:
    """
    BMN inference engine for video action detection
    """
    
    def __init__(self, model_path: str, config: Dict, device: Optional[str] = None):
        """
        Initialize BMN inference engine
        
        Args:
            model_path: Path to trained BMN model
            config: Configuration dictionary
            device: Device to run inference on (e.g., 'cuda' or 'cpu')
        """
        self.config = config
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 Initializing BMN Inference Engine")
        print(f"   Model path: {model_path}")
        print(f"   Device: {self.device}")
        
        # Load model
        self.model, self.checkpoint_info = BMN.load_model(model_path, device=self.device)
        self.model.eval()
        
        print(f"✅ Model loaded successfully!")
        if self.checkpoint_info.get('epoch'):
            print(f"   Trained for {self.checkpoint_info['epoch']} epochs")
        if self.checkpoint_info.get('loss'):
            print(f"   Final training loss: {self.checkpoint_info['loss']:.4f}")
    
    def extract_features(self, video_path: str) -> torch.Tensor:
        """
        Extract features from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Feature tensor [1, C, T]
        """
        print(f"🎬 Extracting features from {video_path}")
        
        # Placeholder feature extraction:
        # In practice, replace this with your backbone feature extractor (e.g., I3D, SlowFast)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize and convert to RGB
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        if not frames:
            raise ValueError(f"No frames extracted from video: {video_path}")
        
        print(f"   Extracted {len(frames)} frames")
        
        # Normalize frames to [0,1]
        frames = np.array(frames, dtype=np.float32) / 255.0
        
        # Convert to tensor and permute to [C, T, H, W]
        frames = torch.FloatTensor(frames).permute(3, 0, 1, 2)
        
        # Resize temporal dimension to model's temporal scale
        temporal_scale = self.config.model.get('temporal_scale', 100)
        if frames.shape[1] != temporal_scale:
            frames = F.interpolate(
                frames.unsqueeze(0), 
                size=(temporal_scale, frames.shape[2], frames.shape[3]),
                mode='trilinear',
                align_corners=False
            ).squeeze(0)
        
        # Global average pooling spatially to get features [C, T]
        features = F.adaptive_avg_pool2d(frames, (1, 1)).squeeze(-1).squeeze(-1)
        
        # Project features to input_dim if needed (dummy projection here)
        input_dim = self.config.model['input_dim']
        if features.shape[0] != input_dim:
            projection = torch.randn(input_dim, features.shape[0])
            features = torch.matmul(projection, features)
        
        # Add batch dimension [1, C, T]
        features = features.unsqueeze(0).to(self.device)
        
        print(f"   Feature shape: {features.shape}")
        return features
    
    def predict_video(self, video_path: str, 
                     confidence_threshold: float = 0.5,
                     nms_threshold: float = 0.7,
                     max_proposals: int = 100) -> Dict:
        """
        Predict action proposals for a video
        
        Args:
            video_path: Path to video file
            confidence_threshold: Minimum confidence for proposals
            nms_threshold: IoU threshold for NMS
            max_proposals: Maximum number of proposals
            
        Returns:
            Dictionary with predictions and metadata
        """
        print(f"🔍 Running inference on {video_path}")
        
        # Extract features
        features = self.extract_features(video_path)
        
        # Forward pass through BMN
        with torch.no_grad():
            outputs = self.model(features)
        
        # Get video duration in seconds (approximate)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or features.shape[2]
        cap.release()
        video_duration = frame_count / fps
        
        # Decode proposals from BMN outputs
        proposals = decode_proposals(
            outputs,
            video_duration=video_duration,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
            max_proposals=max_proposals
        )
        
        # Return results
        return {
            'video_path': video_path,
            'video_duration': video_duration,
            'proposals': proposals[0] if proposals else []
        }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='BMN Inference Script')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained BMN model')
    parser.add_argument('--video_path', type=str, required=True, help='Path to input video file')
    parser.add_argument('--confidence_threshold', type=float, default=0.5, help='Confidence threshold for proposals')
    parser.add_argument('--nms_threshold', type=float, default=0.7, help='NMS IoU threshold')
    parser.add_argument('--max_proposals', type=int, default=100, help='Maximum number of proposals to output')
    parser.add_argument('--device', type=str, default=None, help='Device to run inference on (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load default config (adjust as needed)
    from configs.bmn_config import get_config
    config = get_config('thumos14')  # Change dataset name as needed
    
    inference_engine = BMNInference(
        model_path=args.model_path,
        config=config,
        device=args.device
    )
    
    results = inference_engine.predict_video(
        video_path=args.video_path,
        confidence_threshold=args.confidence_threshold,
        nms_threshold=args.nms_threshold,
        max_proposals=args.max_proposals
    )
    
    print(f"\n🎯 Inference results for video: {results['video_path']}")
    print(f"Duration: {results['video_duration']:.2f} seconds")
    print(f"Number of proposals: {len(results['proposals'])}")
    for i, proposal in enumerate(results['proposals'][:10]):
        print(f"  Proposal {i+1}: {proposal['start_time']:.2f}s - {proposal['end_time']:.2f}s, confidence: {proposal['confidence']:.3f}")
