#!/usr/bin/env python3
"""
Main execution script for BMN
Provides unified interface for training, evaluation, and inference
"""

import argparse
import os
import sys
import json
import torch
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.bmn.bmn_model import BMN
from models.bmn.bmn_loss import BMNLoss
from data.dataset import create_dataset
from configs.bmn_config import get_config
from scripts.train_bmn import BMNTrainer
from scripts.inference_bmn import BMNInference
from utils.evaluation import BMNEvaluator

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='BMN: Boundary-Matching Network for Temporal Action Detection')
    
    # Mode selection
    parser.add_argument('mode', choices=['train', 'eval', 'inference', 'demo'], 
                       help='Mode to run: train, eval, inference, or demo')
    
    # Dataset and configuration
    parser.add_argument('--dataset', type=str, default='thumos14',
                       choices=['thumos14', 'activitynet', 'epic_kitchens'],
                       help='Dataset to use')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to custom configuration file')
    
    # Model paths
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model for evaluation/inference')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint for resuming training')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    
    # Evaluation parameters
    parser.add_argument('--split', type=str, default='val',
                       choices=['train', 'val', 'test'],
                       help='Dataset split for evaluation')
    
    # Inference parameters
    parser.add_argument('--video_path', type=str, default=None,
                       help='Path to video file for inference')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Path to save inference results')
    
    # General parameters
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    return parser.parse_args()


def setup_environment(args):
    """Setup environment and random seeds"""
    # Set random seeds
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    # Set GPU device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        print(f"🔧 Using GPU {args.gpu}")
    else:
        print("⚠️  CUDA not available, using CPU")
    
    # Set environment variables for reproducibility
    os.environ['PYTHONHASHSEED'] = str(args.seed)


def load_config(args):
    """Load configuration based on dataset and custom config"""
    if args.config:
        # Load custom configuration
        print(f"📄 Loading custom config from {args.config}")
        with open(args.config, 'r') as f:
            custom_config = json.load(f)
        
        # Get base config and update with custom settings
        config = get_config(args.dataset)
        config.update(custom_config)
    else:
        # Use default configuration for dataset
        config = get_config(args.dataset)
        print(f"📄 Using default config for {args.dataset}")
    
    # Override with command line arguments
    if args.epochs is not None:
        config.training['num_epochs'] = args.epochs
    if args.batch_size is not None:
        config.training['batch_size'] = args.batch_size
    if args.lr is not None:
        config.training['learning_rate'] = args.lr
    
    return config


def train_mode(args, config):
    """Training mode"""
    print("🚀 Starting BMN Training")
    
    # Create trainer
    trainer = BMNTrainer(config, resume_path=args.resume)
    
    # Start training
    trainer.train()
    
    print("🎉 Training completed!")


def eval_mode(args, config):
    """Evaluation mode"""
    print("📊 Starting BMN Evaluation")
    
    if not args.model_path:
        raise ValueError("Model path is required for evaluation mode")
    
    # Load model
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model, checkpoint_info = BMN.load_model(args.model_path, device=str(device))
    model.eval()
    
    print(f"📂 Loaded model from {args.model_path}")
    if checkpoint_info['epoch']:
        print(f"   Epoch: {checkpoint_info['epoch']}")
    if checkpoint_info['loss']:
        print(f"   Training loss: {checkpoint_info['loss']:.4f}")
    
    # Create evaluator
    evaluator = BMNEvaluator(config)
    
    # Create dataset
    dataset = create_dataset(
        config.dataset['name'],
        split=args.split,
        temporal_scale=config.model['temporal_scale']
    )
    
    # Create data loader
    from torch.utils.data import DataLoader
    data_loader = DataLoader(
        dataset,
        batch_size=1,  # Evaluation typically uses batch size 1
        shuffle=False,
        num_workers=2
    )
    
    # Run evaluation
    results = evaluator.evaluate(model, data_loader)
    
    print("📈 Evaluation Results:")
    for metric, value in results.items():
        print(f"   {metric}: {value:.4f}")


def inference_mode(args, config):
    """Inference mode"""
    print("🔍 Starting BMN Inference")
    
    if not args.model_path:
        raise ValueError("Model path is required for inference mode")
    if not args.video_path:
        raise ValueError("Video path is required for inference mode")
    
    # Create inference engine
    inference_engine = BMNInference(args.model_path, config)
    
    # Run inference
    results = inference_engine.predict_video(args.video_path)
    
    # Save results
    if args.output_path:
        output_path = args.output_path
    else:
        video_name = os.path.splitext(os.path.basename(args.video_path))[0]
        output_path = f"inference_results_{video_name}.json"
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"💾 Results saved to {output_path}")
    print(f"🎯 Detected {len(results['proposals'])} action proposals")


def demo_mode(args, config):
    """Demo mode - shows model capabilities"""
    print("🎪 BMN Demo Mode")
    
    # Print model information
    model = BMN(**config.model)
    model_info = model.get_model_info()
    
    print("\n📋 Model Information:")
    print(f"   Architecture: BMN (Boundary-Matching Network)")
    print(f"   Total parameters: {model_info['total_parameters']:,}")
    print(f"   Trainable parameters: {model_info['trainable_parameters']:,}")
    print(f"   Input dimension: {config.model['input_dim']}")
    print(f"   Hidden dimension: {config.model['hidden_dim']}")
    print(f"   Max duration: {config.model['max_duration']}")
    print(f"   Sample points: {config.model['num_sample_points']}")
    
    print("\n📊 Dataset Information:")
    print(f"   Dataset: {config.dataset['name']}")
    print(f"   Temporal scale: {config.dataset['temporal_scale']}")
    print(f"   Feature FPS: {config.dataset['feature_fps']}")
    
    print("\n🎯 Training Configuration:")
    print(f"   Batch size: {config.training['batch_size']}")
    print(f"   Learning rate: {config.training['learning_rate']}")
    print(f"   Number of epochs: {config.training['num_epochs']}")
    print(f"   Loss weights: TEM={config.loss['tem_loss_weight']}, "
          f"PEM_cls={config.loss['pem_cls_weight']}, PEM_reg={config.loss['pem_reg_weight']}")
    
    # Test model with dummy input
    print("\n🧪 Testing model with dummy input...")
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Create dummy input
    batch_size = 2
    temporal_scale = config.model.get('temporal_scale', 100)
    dummy_input = torch.randn(batch_size, config.model['input_dim'], temporal_scale).to(device)
    
    with torch.no_grad():
        outputs = model(dummy_input)
    
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Start probs shape: {outputs['start_probs'].shape}")
    print(f"   End probs shape: {outputs['end_probs'].shape}")
    print(f"   BM confidence map shape: {outputs['bm_confidence_map'].shape}")
    
    print("\n✅ Demo completed successfully!")


def main():
    """Main function"""
    print("🎬 BMN: Boundary-Matching Network for Temporal Action Detection")
    print("=" * 70)
    
    # Parse arguments
    args = parse_arguments()
    
    # Setup environment
    setup_environment(args)
    
    # Load configuration
    config = load_config(args)
    
    # Print basic information
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Mode: {args.mode}")
    print(f"📊 Dataset: {args.dataset}")
    print(f"🔧 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    try:
        # Execute based on mode
        if args.mode == 'train':
            train_mode(args, config)
        elif args.mode == 'eval':
            eval_mode(args, config)
        elif args.mode == 'inference':
            inference_mode(args, config)
        elif args.mode == 'demo':
            demo_mode(args, config)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    print(f"\n📅 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
