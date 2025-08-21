# # scripts/extract_epic_features.py
# import torch
# import cv2
# import numpy as np
# import os
# from torchvision import transforms
# import torch.nn.functional as F

# def extract_features_from_video(video_path, output_path, feature_dim=512):
#     """Extract features from video using a simple CNN backbone"""
    
#     # Load video
#     cap = cv2.VideoCapture(video_path)
#     frames = []
    
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         # Resize and normalize
#         frame = cv2.resize(frame, (224, 224))
#         frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         frames.append(frame)
    
#     cap.release()
    
#     if not frames:
#         print(f"No frames extracted from {video_path}")
#         return
    
#     # Convert to tensor and extract features
#     # This is a simplified feature extraction - replace with proper backbone
#     frames = np.array(frames, dtype=np.float32) / 255.0
    
#     # Sample frames (e.g., every 8th frame for efficiency)
#     sampled_frames = frames[::8]  # Adjust sampling rate as needed
    
#     # Create dummy features (replace with actual feature extractor)
#     features = np.random.randn(len(sampled_frames), feature_dim).astype(np.float32)
    
#     # Save features
#     np.save(output_path, features)
#     print(f"✅ Extracted {len(sampled_frames)} features from {video_path}")
#     print(f"💾 Saved to {output_path}")

# # Extract features for your 5 videos
# video_list = ['P01_01', 'P01_02', 'P01_03', 'P01_04', 'P01_05']
# video_dir = 'data/epic_kitchens/videos'
# feature_dir = 'data/epic_kitchens/features'

# os.makedirs(feature_dir, exist_ok=True)

# for video_id in video_list:
#     video_path = os.path.join(video_dir, f'{video_id}.MP4')
#     feature_path = os.path.join(feature_dir, f'{video_id}.npy')
    
#     if os.path.exists(video_path):
#         extract_features_from_video(video_path, feature_path)
#     else:
#         print(f"❌ Video not found: {video_path}")

#!/usr/bin/env python3
"""
Feature extraction script for EPIC Kitchen 100 videos
Extracts features using pre-trained video backbones and saves as .npy files
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import os
import argparse
from tqdm import tqdm
import torchvision.transforms as transforms
from torchvision.models.video import r3d_18, mc3_18
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class VideoFeatureExtractor:
    """
    Extract features from videos using pre-trained backbones
    """
    
    def __init__(self, backbone='slowfast', device='cuda'):
        """
        Initialize feature extractor
        
        Args:
            backbone: Type of backbone ('slowfast', 'i3d', 'r3d')
            device: Device to run extraction on (e.g., 'cuda' or 'cpu')
        """
        self.device = device
        self.backbone_type = backbone
        
        print(f"🔧 Initializing {backbone} feature extractor on {device}")
        
        # Load pre-trained backbone
        if backbone == 'slowfast':
            self.model = self._load_slowfast()
            self.feature_dim = 2304  # SlowFast feature dimension
        elif backbone == 'i3d':
            self.model = self._load_i3d()
            self.feature_dim = 1024  # I3D feature dimension
        elif backbone == 'r3d':
            self.model = self._load_r3d()
            self.feature_dim = 512   # R3D feature dimension
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        self.model.eval()
        self.model.to(device)
        
        # Video preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Feature extractor initialized with {self.feature_dim}D features")
    
    def _load_slowfast(self):
        """Load SlowFast model (simplified version using R3D as placeholder)"""
        # For actual SlowFast, you'd need to install and use the official implementation
        # Here we use R3D as a placeholder
        print("⚠️  Using R3D as SlowFast placeholder. Install actual SlowFast for better results.")
        model = r3d_18(pretrained=True)
        # Remove final classification layer
        model.fc = nn.Identity()
        return model
    
    def _load_i3d(self):
        """Load I3D model (using R3D as placeholder)"""
        print("⚠️  Using R3D as I3D placeholder. Install actual I3D for better results.")
        model = r3d_18(pretrained=True)
        model.fc = nn.Identity()
        return model
    
    def _load_r3d(self):
        """Load R3D model"""
        model = r3d_18(pretrained=True)
        model.fc = nn.Identity()
        return model
    
    def extract_video_features(self, video_path, clip_length=16, stride=8):
        """
        Extract features from a single video
        
        Args:
            video_path: Path to video file
            clip_length: Number of frames per clip
            stride: Stride between clips
            
        Returns:
            features: Numpy array of shape [num_clips, feature_dim]
        """
        print(f"🎬 Processing video: {os.path.basename(video_path)}")
        
        # Load video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        if len(frames) < clip_length:
            print(f"⚠️  Video too short ({len(frames)} frames), padding...")
            # Pad with last frame
            while len(frames) < clip_length:
                frames.append(frames[-1])
        
        print(f"   Total frames: {len(frames)}")
        
        # Extract clips
        clips = []
        for start_idx in range(0, len(frames) - clip_length + 1, stride):
            clip_frames = frames[start_idx:start_idx + clip_length]
            
            # Preprocess frames
            processed_frames = []
            for frame in clip_frames:
                processed_frame = self.transform(frame)
                processed_frames.append(processed_frame)
            
            # Stack frames: [T, C, H, W]
            clip_tensor = torch.stack(processed_frames)
            # Rearrange to [C, T, H, W] for video models
            clip_tensor = clip_tensor.permute(1, 0, 2, 3)
            clips.append(clip_tensor)
        
        if not clips:
            # If no clips extracted, use the whole video as one clip
            clip_frames = frames[:clip_length]
            processed_frames = []
            for frame in clip_frames:
                processed_frame = self.transform(frame)
                processed_frames.append(processed_frame)
            clip_tensor = torch.stack(processed_frames).permute(1, 0, 2, 3)
            clips.append(clip_tensor)
        
        print(f"   Extracted {len(clips)} clips")
        
        # Extract features
        features = []
        with torch.no_grad():
            for clip in tqdm(clips, desc="Extracting features"):
                clip = clip.unsqueeze(0).to(self.device)  # Add batch dimension
                
                try:
                    feature = self.model(clip)
                    if isinstance(feature, tuple):
                        feature = feature[0]  # Take first output if tuple
                    
                    # Global average pooling if needed
                    if len(feature.shape) > 2:
                        feature = torch.mean(feature, dim=list(range(2, len(feature.shape))))
                    
                    features.append(feature.cpu().numpy())
                except Exception as e:
                    print(f"❌ Error processing clip: {e}")
                    # Use zero features as fallback
                    features.append(np.zeros((1, self.feature_dim)))
        
        # Stack all features
        features = np.vstack(features)  # [num_clips, feature_dim]
        
        print(f"✅ Extracted features shape: {features.shape}")
        return features
    
    def extract_dataset_features(self, video_dir, output_dir, video_list=None):
        """
        Extract features for all videos in a dataset
        
        Args:
            video_dir: Directory containing video files
            output_dir: Directory to save .npy feature files
            video_list: List of specific videos to process (optional)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get list of videos to process
        if video_list is None:
            video_files = [f for f in os.listdir(video_dir) 
                          if f.endswith(('.mp4', '.avi', '.mov', '.MP4'))]
        else:
            video_files = [f"{vid}.MP4" for vid in video_list if os.path.exists(os.path.join(video_dir, f"{vid}.MP4"))]
        
        print(f"📊 Found {len(video_files)} videos to process")
        
        for video_file in tqdm(video_files, desc="Processing videos"):
            video_path = os.path.join(video_dir, video_file)
            video_name = os.path.splitext(video_file)[0]
            output_path = os.path.join(output_dir, f"{video_name}.npy")
            
            # Skip if already processed
            if os.path.exists(output_path):
                print(f"⏭️  Skipping {video_name} (already exists)")
                continue
            
            try:
                # Extract features
                features = self.extract_video_features(video_path)
                
                # Save features
                np.save(output_path, features)
                print(f"💾 Saved features to {output_path}")
                
            except Exception as e:
                print(f"❌ Error processing {video_name}: {e}")
                continue
        
        print("🎉 Feature extraction completed!")


def main():
    parser = argparse.ArgumentParser(description='Extract features from EPIC Kitchen videos')
    parser.add_argument('--video_dir', type=str, required=True,
                       help='Directory containing video files')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Directory to save .npy feature files')
    parser.add_argument('--backbone', type=str, default='r3d',
                       choices=['slowfast', 'i3d', 'r3d'],
                       help='Backbone network for feature extraction')
    parser.add_argument('--video_list', type=str, nargs='+', default=None,
                       help='Specific videos to process (e.g., P01_01 P01_02)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use for extraction')
    
    args = parser.parse_args()
    
    # Create feature extractor
    extractor = VideoFeatureExtractor(backbone=args.backbone, device=args.device)
    
    # Extract features
    extractor.extract_dataset_features(
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        video_list=args.video_list
    )


if __name__ == "__main__":
    main()


""" run below code on videos for .npy file # Extract features from your 5 videos
python scripts/extract_epic_features.py --video_dir data/epic_kitchens/videos --output_dir data/epic_kitchens/features --backbone r3d --video_list P01_101 P01_102 P01_103 P01_104 P01_105
"""