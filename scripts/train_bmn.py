#!/usr/bin/env python3
"""
Training script for BMN (Boundary-Matching Network)
Supports multiple datasets and comprehensive logging
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
import argparse
import json
import numpy as np
from datetime import datetime
from tqdm import tqdm
import logging
from typing import Dict, List, Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bmn.bmn_model import BMN
from models.bmn.bmn_loss import BMNLoss
from data.dataset import create_dataset
from configs.bmn_config import get_config
from utils.evaluation import BMNEvaluator
from utils.post_processing import generate_proposals, apply_nms

class BMNTrainer:
    """
    Comprehensive trainer for BMN with logging, checkpointing, and evaluation
    """
    
    def __init__(self, config_name: str = 'thumos14', resume_path: Optional[str] = None):
        """
        Initialize BMN trainer
        
        Args:
            config_name: Name of the configuration to use
            resume_path: Path to checkpoint for resuming training
        """
        # Load configuration
        self.config = get_config(config_name)
        self.device = torch.device(self.config.device)
        
        # Setup directories
        self.setup_directories()
        
        # Setup logging
        self.setup_logging()
        
        # Initialize model, optimizer, and loss
        self.setup_model()
        self.setup_training()
        
        # Initialize data loaders
        self.setup_data()
        
        # Initialize evaluator
        self.evaluator = BMNEvaluator(self.config)
        
        # Training state
        self.start_epoch = 0
        self.best_mAP = 0.0
        self.train_losses = []
        self.val_mAPs = []
        
        # Resume from checkpoint if provided
        if resume_path:
            self.resume_training(resume_path)
        
        self.logger.info("BMN Trainer initialized successfully!")
        self.logger.info(f"Configuration: {config_name}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {self.get_model_parameters():,}")
    
    def setup_directories(self):
        """Setup output directories"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = f"bmn_{self.config.dataset['name']}_{timestamp}"
        
        # Create directories
        self.output_dir = os.path.join(self.config.paths['output_root'], self.experiment_name)
        self.checkpoint_dir = os.path.join(self.output_dir, 'checkpoints')
        self.log_dir = os.path.join(self.output_dir, 'logs')
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save configuration
        config_path = os.path.join(self.output_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config.__dict__, f, indent=2, default=str)
    
    def setup_logging(self):
        """Setup comprehensive logging"""
        # Create logger
        self.logger = logging.getLogger('BMNTrainer')
        self.logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # File handler
        log_file = os.path.join(self.log_dir, 'training.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def setup_model(self):
        """Initialize BMN model"""
        self.model = BMN(**self.config.model)
        self.model = self.model.to(self.device)
        
        # Print model information
        model_info = self.model.get_model_info()
        self.logger.info(f"Model architecture: BMN")
        self.logger.info(f"Total parameters: {model_info['total_parameters']:,}")
        self.logger.info(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    
    def setup_training(self):
        """Initialize optimizer, scheduler, and loss function"""
        # Loss function
        self.criterion = BMNLoss(**self.config.loss)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.training['learning_rate'],
            weight_decay=self.config.training['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config.training.get('lr_step_size', 15),
            gamma=self.config.training.get('lr_gamma', 0.5)
        )
        
        self.logger.info("Training setup completed")
        self.logger.info(f"Optimizer: Adam (lr={self.config.training['learning_rate']})")
        self.logger.info(f"Scheduler: StepLR")
    
    def setup_data(self):
        """Initialize data loaders"""
        # Training dataset
        train_dataset = create_dataset(
            self.config.dataset['name'], 
            split='train',
            temporal_scale=self.config.model['temporal_scale']
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training['batch_size'],
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=True
        )
        
        # Validation dataset
        val_dataset = create_dataset(
            self.config.dataset['name'],
            split='val',
            temporal_scale=self.config.model['temporal_scale']
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.training['batch_size'],
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory
        )
        
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        self.logger.info(f"Batch size: {self.config.training['batch_size']}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        epoch_losses = {
            'total_loss': [],
            'tem_loss': [],
            'start_loss': [],
            'end_loss': [],
            'pem_cls_loss': [],
            'pem_reg_loss': []
        }
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.training["num_epochs"]}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            features = batch['features'].to(self.device)
            targets = {
                'start_labels': batch['start_labels'].to(self.device),
                'end_labels': batch['end_labels'].to(self.device),
                'bm_cls_labels': batch['bm_cls_labels'].to(self.device),
                'bm_reg_labels': batch['bm_reg_labels'].to(self.device)
            }
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(features)
            
            # Calculate loss
            losses = self.criterion(predictions, targets)
            
            # Backward pass
            losses['total_loss'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Record losses
            for key, value in losses.items():
                epoch_losses[key].append(value.item())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{losses['total_loss'].item():.4f}",
                'TEM': f"{losses['tem_loss'].item():.4f}",
                'PEM': f"{losses['pem_cls_loss'].item():.4f}"
            })
            
            # Log batch losses periodically
            if batch_idx % self.config.training['log_interval'] == 0:
                self.logger.info(
                    f"Epoch {epoch+1}, Batch {batch_idx}/{len(self.train_loader)}: "
                    f"Loss={losses['total_loss'].item():.4f}, "
                    f"TEM={losses['tem_loss'].item():.4f}, "
                    f"PEM_cls={losses['pem_cls_loss'].item():.4f}, "
                    f"PEM_reg={losses['pem_reg_loss'].item():.4f}"
                )
        
        # Calculate average losses
        avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        
        return avg_losses
    
    def validate_epoch(self, epoch: int) -> float:
        """Validate for one epoch"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                # Move data to device
                features = batch['features'].to(self.device)
                
                # Forward pass
                predictions = self.model(features)
                
                # Generate proposals
                proposals = self.model.generate_proposals(predictions)
                
                # Store predictions and targets
                for i in range(len(proposals)):
                    video_name = batch['video_name'][i]
                    duration = batch['duration'][i].item()
                    
                    all_predictions.append({
                        'video_name': video_name,
                        'proposals': proposals[i],
                        'duration': duration
                    })
        
        # Evaluate using evaluator
        mAP = self.evaluator.evaluate(all_predictions)
        
        return mAP
    
    def save_checkpoint(self, epoch: int, mAP: float, is_best: bool = False):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'mAP': mAP,
            'best_mAP': self.best_mAP,
            'config': self.config.__dict__,
            'train_losses': self.train_losses,
            'val_mAPs': self.val_mAPs
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"💾 New best model saved! mAP: {mAP:.4f}")
        
        self.logger.info(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def resume_training(self, resume_path: str):
        """Resume training from checkpoint"""
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        
        checkpoint = torch.load(resume_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load training state
        self.start_epoch = checkpoint['epoch']
        self.best_mAP = checkpoint['best_mAP']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_mAPs = checkpoint.get('val_mAPs', [])
        
        self.logger.info(f"📂 Resumed training from epoch {self.start_epoch}")
        self.logger.info(f"📈 Best mAP so far: {self.best_mAP:.4f}")
    
    def train(self):
        """Main training loop"""
        self.logger.info("🚀 Starting BMN training")
        self.logger.info(f"📊 Training for {self.config.training['num_epochs']} epochs")
        
        for epoch in range(self.start_epoch, self.config.training['num_epochs']):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"📅 Epoch {epoch+1}/{self.config.training['num_epochs']}")
            self.logger.info(f"📈 Learning rate: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Training
            train_losses = self.train_epoch(epoch)
            self.train_losses.append(train_losses)
            
            # Validation
            if (epoch + 1) % self.config.training.get('val_interval', 1) == 0:
                val_mAP = self.validate_epoch(epoch)
                self.val_mAPs.append(val_mAP)
                
                # Check if best model
                is_best = val_mAP > self.best_mAP
                if is_best:
                    self.best_mAP = val_mAP
                
                self.logger.info(f"📊 Validation mAP: {val_mAP:.4f}")
                self.logger.info(f"🏆 Best mAP: {self.best_mAP:.4f}")
                
                # Save checkpoint
                if (epoch + 1) % self.config.training['save_interval'] == 0:
                    self.save_checkpoint(epoch, val_mAP, is_best)
            
            # Update learning rate
            self.scheduler.step()
            
            # Log epoch summary
            self.logger.info(f"📈 Training losses:")
            for key, value in train_losses.items():
                self.logger.info(f"   {key}: {value:.4f}")
        
        # Final save
        self.save_checkpoint(
            self.config.training['num_epochs'] - 1,
            self.val_mAPs[-1] if self.val_mAPs else 0.0,
            False
        )
        
        self.logger.info("🎉 Training completed!")
        self.logger.info(f"🏆 Best validation mAP: {self.best_mAP:.4f}")
        self.logger.info(f"📁 Results saved to: {self.output_dir}")
    
    def get_model_parameters(self) -> int:
        """Get total number of model parameters"""
        return sum(p.numel() for p in self.model.parameters())


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train BMN for Temporal Action Detection')
    parser.add_argument('--config', type=str, default='thumos14',
                       help='Configuration name (thumos14, activitynet, epic_kitchens)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint for resuming training')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID')
    
    args = parser.parse_args()
    
    # Set GPU device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        print(f"🔧 Using GPU {args.gpu}")
    else:
        print("⚠️  CUDA not available, using CPU")
    
    # Create trainer and start training
    trainer = BMNTrainer(config_name=args.config, resume_path=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
