#!/usr/bin/env python3
"""
Visualization utilities for BMN
Includes result visualization and performance analysis
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import seaborn as sns
import json
import os
from typing import Dict, List, Tuple, Optional
import pandas as pd

class BMNVisualizer:
    """
    Comprehensive visualization tools for BMN results and analysis
    """
    
    def __init__(self, config):
        """
        Initialize visualizer
        
        Args:
            config: Configuration object
        """
        self.config = config
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        print("🎨 BMN Visualizer initialized")
    
    def plot_training_curves(self, train_losses: List[Dict], val_mAPs: List[float], 
                           save_path: str = None):
        """
        Plot training and validation curves
        
        Args:
            train_losses: List of training loss dictionaries
            val_mAPs: List of validation mAP values
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot training losses
        epochs = range(1, len(train_losses) + 1)
        
        # Extract loss components
        total_losses = [loss['total_loss'] for loss in train_losses]
        tem_losses = [loss['tem_loss'] for loss in train_losses]
        pem_cls_losses = [loss['pem_cls_loss'] for loss in train_losses]
        pem_reg_losses = [loss['pem_reg_loss'] for loss in train_losses]
        
        ax1.plot(epochs, total_losses, label='Total Loss', linewidth=2)
        ax1.plot(epochs, tem_losses, label='TEM Loss', linewidth=2)
        ax1.plot(epochs, pem_cls_losses, label='PEM Cls Loss', linewidth=2)
        ax1.plot(epochs, pem_reg_losses, label='PEM Reg Loss', linewidth=2)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Losses')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot validation mAP
        val_epochs = range(1, len(val_mAPs) + 1)
        ax2.plot(val_epochs, val_mAPs, 'o-', linewidth=2, markersize=6)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('mAP (%)')
        ax2.set_title('Validation mAP')
        ax2.grid(True, alpha=0.3)
        
        # Add best mAP annotation
        best_mAP = max(val_mAPs)
        best_epoch = val_mAPs.index(best_mAP) + 1
        ax2.annotate(f'Best: {best_mAP:.2f}%', 
                    xy=(best_epoch, best_mAP),
                    xytext=(best_epoch + 2, best_mAP + 1),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=12, color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training curves saved to {save_path}")
        
        plt.show()
    
    def plot_confidence_map(self, bm_confidence_map: np.ndarray, 
                           video_name: str = "sample", save_path: str = None):
        """
        Visualize BM confidence map
        
        Args:
            bm_confidence_map: BM confidence map [D, T]
            video_name: Name of the video
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot classification confidence
        im1 = ax1.imshow(bm_confidence_map[0], aspect='auto', cmap='viridis')
        ax1.set_title(f'BM Classification Confidence - {video_name}')
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Duration')
        plt.colorbar(im1, ax=ax1)
        
        # Plot regression confidence
        im2 = ax2.imshow(bm_confidence_map[1], aspect='auto', cmap='plasma')
        ax2.set_title(f'BM Regression Confidence - {video_name}')
        ax2.set_xlabel('Time Steps')
        ax2.set_ylabel('Duration')
        plt.colorbar(im2, ax=ax2)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"🗺️ Confidence map saved to {save_path}")
        
        plt.show()
    
    def plot_boundary_predictions(self, start_probs: np.ndarray, end_probs: np.ndarray,
                                ground_truth: List[Tuple], video_name: str = "sample",
                                save_path: str = None):
        """
        Visualize boundary predictions vs ground truth
        
        Args:
            start_probs: Start boundary probabilities [T]
            end_probs: End boundary probabilities [T]
            ground_truth: List of (start, end) ground truth segments
            video_name: Name of the video
            save_path: Path to save the plot
        """
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 10))
        
        time_steps = np.arange(len(start_probs))
        
        # Plot start probabilities
        ax1.plot(time_steps, start_probs, 'b-', linewidth=2, label='Start Probabilities')
        ax1.set_title(f'Start Boundary Predictions - {video_name}')
        ax1.set_ylabel('Probability')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Add ground truth start boundaries
        for start, end in ground_truth:
            ax1.axvline(x=start, color='red', linestyle='--', alpha=0.7, label='GT Start' if start == ground_truth[0][0] else "")
        
        # Plot end probabilities
        ax2.plot(time_steps, end_probs, 'g-', linewidth=2, label='End Probabilities')
        ax2.set_title(f'End Boundary Predictions - {video_name}')
        ax2.set_ylabel('Probability')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add ground truth end boundaries
        for start, end in ground_truth:
            ax2.axvline(x=end, color='red', linestyle='--', alpha=0.7, label='GT End' if end == ground_truth[0][1] else "")
        
        # Combined view
        ax3.plot(time_steps, start_probs, 'b-', linewidth=2, label='Start Probs', alpha=0.7)
        ax3.plot(time_steps, end_probs, 'g-', linewidth=2, label='End Probs', alpha=0.7)
        ax3.set_title(f'Combined Boundary Predictions - {video_name}')
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Probability')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Add ground truth segments as rectangles
        for i, (start, end) in enumerate(ground_truth):
            rect = patches.Rectangle((start, 0), end - start, 1, 
                                   linewidth=2, edgecolor='red', 
                                   facecolor='red', alpha=0.2,
                                   label='GT Segments' if i == 0 else "")
            ax3.add_patch(rect)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📈 Boundary predictions saved to {save_path}")
        
        plt.show()
    
    def plot_proposal_results(self, proposals: List[Dict], ground_truth: List[Dict],
                            video_duration: float, video_name: str = "sample",
                            save_path: str = None):
        """
        Visualize proposal results vs ground truth
        
        Args:
            proposals: List of predicted proposals
            ground_truth: List of ground truth actions
            video_duration: Duration of the video in seconds
            video_name: Name of the video
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        # Plot ground truth
        for i, gt in enumerate(ground_truth):
            start_time = gt.get('start_time', gt.get('segment', [0, 1])[0])
            end_time = gt.get('end_time', gt.get('segment', [0, 1])[1])
            
            rect = patches.Rectangle((start_time, i + 0.1), end_time - start_time, 0.8,
                                   linewidth=2, edgecolor='green', facecolor='green',
                                   alpha=0.6, label='Ground Truth' if i == 0 else "")
            ax.add_patch(rect)
            
            # Add action label
            ax.text(start_time + (end_time - start_time) / 2, i + 0.5,
                   gt.get('label', f'Action {i}'), ha='center', va='center',
                   fontsize=10, fontweight='bold')
        
        # Plot predictions
        y_offset = len(ground_truth) + 1
        for i, prop in enumerate(proposals[:10]):  # Show top 10 proposals
            start_time = prop['start_time']
            end_time = prop['end_time']
            confidence = prop['confidence']
            
            # Color based on confidence
            color = plt.cm.Blues(confidence)
            
            rect = patches.Rectangle((start_time, y_offset + i + 0.1), 
                                   end_time - start_time, 0.8,
                                   linewidth=1, edgecolor='blue', 
                                   facecolor=color, alpha=0.8,
                                   label='Predictions' if i == 0 else "")
            ax.add_patch(rect)
            
            # Add confidence score
            ax.text(start_time + (end_time - start_time) / 2, y_offset + i + 0.5,
                   f'{confidence:.3f}', ha='center', va='center',
                   fontsize=8)
        
        ax.set_xlim(0, video_duration)
        ax.set_ylim(0, y_offset + min(10, len(proposals)) + 1)
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Actions')
        ax.set_title(f'Action Detection Results - {video_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"🎯 Proposal results saved to {save_path}")
        
        plt.show()
    
    def plot_performance_comparison(self, results: Dict[str, float], 
                                  save_path: str = None):
        """
        Plot performance comparison across different IoU thresholds
        
        Args:
            results: Dictionary with IoU thresholds as keys and mAP as values
            save_path: Path to save the plot
        """
        iou_thresholds = list(results.keys())
        mAP_values = list(results.values())
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        bars = ax.bar(iou_thresholds, mAP_values, color='skyblue', 
                     edgecolor='navy', linewidth=1.5)
        
        # Add value labels on bars
        for bar, value in zip(bars, mAP_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        ax.set_xlabel('IoU Threshold')
        ax.set_ylabel('mAP (%)')
        ax.set_title('Performance Across Different IoU Thresholds')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Set y-axis to start from 0
        ax.set_ylim(0, max(mAP_values) * 1.1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Performance comparison saved to {save_path}")
        
        plt.show()
    
    def create_evaluation_report(self, results: Dict, predictions: List[Dict],
                               save_dir: str):
        """
        Create comprehensive evaluation report with multiple visualizations
        
        Args:
            results: Evaluation results dictionary
            predictions: List of predictions
            save_dir: Directory to save all visualizations
        """
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"📋 Creating comprehensive evaluation report in {save_dir}")
        
        # 1. Performance comparison plot
        if 'detailed_results' in results:
            self.plot_performance_comparison(
                results['detailed_results'],
                save_path=os.path.join(save_dir, 'performance_comparison.png')
            )
        
        # 2. Confidence distribution
        if predictions:
            confidences = [pred['confidence'] for pred_list in predictions 
                          for pred in pred_list.get('proposals', [])]
            
            if confidences:
                plt.figure(figsize=(10, 6))
                plt.hist(confidences, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
                plt.xlabel('Confidence Score')
                plt.ylabel('Frequency')
                plt.title('Distribution of Prediction Confidence Scores')
                plt.grid(True, alpha=0.3)
                
                conf_save_path = os.path.join(save_dir, 'confidence_distribution.png')
                plt.savefig(conf_save_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"📊 Confidence distribution saved to {conf_save_path}")
        
        # 3. Duration distribution
        if predictions:
            durations = [pred['end_time'] - pred['start_time'] 
                        for pred_list in predictions 
                        for pred in pred_list.get('proposals', [])]
            
            if durations:
                plt.figure(figsize=(10, 6))
                plt.hist(durations, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
                plt.xlabel('Duration (seconds)')
                plt.ylabel('Frequency')
                plt.title('Distribution of Predicted Action Durations')
                plt.grid(True, alpha=0.3)
                
                dur_save_path = os.path.join(save_dir, 'duration_distribution.png')
                plt.savefig(dur_save_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"📊 Duration distribution saved to {dur_save_path}")
        
        # 4. Summary statistics
        summary_path = os.path.join(save_dir, 'evaluation_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("BMN Evaluation Summary\n")
            f.write("=" * 50 + "\n\n")
            
            if 'avg_mAP' in results:
                f.write(f"Average mAP: {results['avg_mAP']:.4f}\n\n")
            
            if 'detailed_results' in results:
                f.write("Detailed Results:\n")
                for iou, mAP in results['detailed_results'].items():
                    f.write(f"  mAP@{iou}: {mAP:.4f}\n")
                f.write("\n")
            
            if predictions:
                total_predictions = sum(len(pred_list.get('proposals', [])) 
                                      for pred_list in predictions)
                f.write(f"Total Predictions: {total_predictions}\n")
                f.write(f"Total Videos: {len(predictions)}\n")
                f.write(f"Average Predictions per Video: {total_predictions / len(predictions):.2f}\n")
        
        print(f"📄 Evaluation summary saved to {summary_path}")
        print("✅ Comprehensive evaluation report created!")


def test_visualizer():
    """Test the BMN visualizer with dummy data"""
    print("🧪 Testing BMN Visualizer...")
    
    # Create dummy config
    class DummyConfig:
        def __init__(self):
            self.dataset = {'name': 'thumos14'}
    
    config = DummyConfig()
    visualizer = BMNVisualizer(config)
    
    # Test training curves
    dummy_losses = [
        {'total_loss': 2.5, 'tem_loss': 1.0, 'pem_cls_loss': 0.8, 'pem_reg_loss': 0.7},
        {'total_loss': 2.0, 'tem_loss': 0.8, 'pem_cls_loss': 0.6, 'pem_reg_loss': 0.6},
        {'total_loss': 1.5, 'tem_loss': 0.6, 'pem_cls_loss': 0.5, 'pem_reg_loss': 0.4}
    ]
    dummy_mAPs = [45.2, 52.8, 58.3]
    
    visualizer.plot_training_curves(dummy_losses, dummy_mAPs)
    
    # Test confidence map
    dummy_confidence_map = np.random.rand(2, 64, 100)
    visualizer.plot_confidence_map(dummy_confidence_map)
    
    print("✅ Visualizer test completed!")


if __name__ == "__main__":
    test_visualizer()
