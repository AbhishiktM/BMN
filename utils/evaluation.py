#!/usr/bin/env python3
"""
Evaluation utilities for BMN
Includes metrics calculation and result analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import os

class BMNEvaluator:
    """
    Comprehensive evaluator for BMN with multiple metrics and analysis
    """
    
    def __init__(self, config):
        """
        Initialize evaluator
        
        Args:
            config: Configuration object containing evaluation settings
        """
        self.config = config
        self.dataset_name = config.dataset['name']
        
        # IoU thresholds for different datasets
        if self.dataset_name == 'thumos14':
            self.iou_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        elif self.dataset_name == 'activitynet':
            self.iou_thresholds = np.arange(0.5, 1.0, 0.05).tolist()
        elif self.dataset_name == 'epic_kitchens':
            self.iou_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
        else:
            self.iou_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        
        print(f"🔧 BMN Evaluator initialized for {self.dataset_name}")
        print(f"📊 IoU thresholds: {self.iou_thresholds}")
    
    def evaluate(self, predictions: List[Dict]) -> float:
        """
        Evaluate predictions and return average mAP
        
        Args:
            predictions: List of prediction dictionaries
            
        Returns:
            Average mAP across all IoU thresholds
        """
        # Load ground truth annotations
        gt_annotations = self.load_ground_truth()
        
        # Calculate mAP for each IoU threshold
        mAPs = []
        detailed_results = {}
        
        for iou_thresh in self.iou_thresholds:
            mAP = self.calculate_mAP(predictions, gt_annotations, iou_thresh)
            mAPs.append(mAP)
            detailed_results[f'mAP@{iou_thresh:.2f}'] = mAP
            
            print(f"📈 mAP@{iou_thresh:.2f}: {mAP:.4f}")
        
        # Calculate average mAP
        avg_mAP = np.mean(mAPs)
        detailed_results['avg_mAP'] = avg_mAP
        
        print(f"🏆 Average mAP: {avg_mAP:.4f}")
        
        # Save detailed results
        self.save_results(detailed_results, predictions)
        
        return avg_mAP
    
    def load_ground_truth(self) -> Dict:
        """Load ground truth annotations"""
        # This would load the actual ground truth annotations
        # For now, return a placeholder
        print("📂 Loading ground truth annotations...")
        
        # TODO: Implement actual ground truth loading based on dataset
        gt_annotations = {}
        
        return gt_annotations
    
    def calculate_mAP(self, predictions: List[Dict], gt_annotations: Dict, 
                     iou_threshold: float) -> float:
        """
        Calculate mean Average Precision for given IoU threshold
        
        Args:
            predictions: List of predictions
            gt_annotations: Ground truth annotations
            iou_threshold: IoU threshold for positive detection
            
        Returns:
            Mean Average Precision
        """
        # Group predictions by video
        video_predictions = {}
        for pred in predictions:
            video_name = pred['video_name']
            if video_name not in video_predictions:
                video_predictions[video_name] = []
            video_predictions[video_name].extend(pred['proposals'])
        
        # Calculate AP for each video
        video_APs = []
        
        for video_name, video_preds in video_predictions.items():
            if video_name in gt_annotations:
                gt_segments = gt_annotations[video_name]
                ap = self.calculate_video_AP(video_preds, gt_segments, iou_threshold)
                video_APs.append(ap)
        
        # Return mean AP
        return np.mean(video_APs) if video_APs else 0.0
    
    def calculate_video_AP(self, predictions: List[Dict], ground_truth: List[Dict],
                          iou_threshold: float) -> float:
        """
        Calculate Average Precision for a single video
        
        Args:
            predictions: List of predictions for the video
            ground_truth: List of ground truth segments
            iou_threshold: IoU threshold
            
        Returns:
            Average Precision for the video
        """
        if not predictions or not ground_truth:
            return 0.0
        
        # Sort predictions by confidence
        predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        # Calculate IoU between predictions and ground truth
        num_gt = len(ground_truth)
        tp = np.zeros(len(predictions))
        fp = np.zeros(len(predictions))
        
        gt_matched = np.zeros(num_gt, dtype=bool)
        
        for i, pred in enumerate(predictions):
            # Find best matching ground truth
            best_iou = 0.0
            best_gt_idx = -1
            
            for j, gt in enumerate(ground_truth):
                iou = self.calculate_temporal_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            # Check if prediction is positive
            if best_iou >= iou_threshold and not gt_matched[best_gt_idx]:
                tp[i] = 1
                gt_matched[best_gt_idx] = True
            else:
                fp[i] = 1
        
        # Calculate precision and recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        recall = tp_cumsum / num_gt
        
        # Calculate AP using 11-point interpolation
        ap = self.calculate_ap_11_point(precision, recall)
        
        return ap
    
    def calculate_temporal_iou(self, pred: Dict, gt: Dict) -> float:
        """
        Calculate temporal IoU between prediction and ground truth
        
        Args:
            pred: Prediction dictionary with 'start_time' and 'end_time'
            gt: Ground truth dictionary with 'start_time' and 'end_time'
            
        Returns:
            Temporal IoU
        """
        # Get temporal boundaries
        pred_start = pred['start_time']
        pred_end = pred['end_time']
        gt_start = gt['start_time']
        gt_end = gt['end_time']
        
        # Calculate intersection
        intersection_start = max(pred_start, gt_start)
        intersection_end = min(pred_end, gt_end)
        intersection = max(0, intersection_end - intersection_start)
        
        # Calculate union
        pred_duration = pred_end - pred_start
        gt_duration = gt_end - gt_start
        union = pred_duration + gt_duration - intersection
        
        # Calculate IoU
        iou = intersection / (union + 1e-8)
        
        return iou
    
    def calculate_ap_11_point(self, precision: np.ndarray, recall: np.ndarray) -> float:
        """
        Calculate Average Precision using 11-point interpolation
        
        Args:
            precision: Precision values
            recall: Recall values
            
        Returns:
            Average Precision
        """
        # 11-point interpolation
        recall_thresholds = np.linspace(0, 1, 11)
        interpolated_precision = np.zeros(11)
        
        for i, r_thresh in enumerate(recall_thresholds):
            # Find precisions for recalls >= r_thresh
            valid_precisions = precision[recall >= r_thresh]
            if len(valid_precisions) > 0:
                interpolated_precision[i] = np.max(valid_precisions)
            else:
                interpolated_precision[i] = 0.0
        
        # Calculate AP as mean of interpolated precisions
        ap = np.mean(interpolated_precision)
        
        return ap
    
    def save_results(self, results: Dict, predictions: List[Dict]):
        """Save evaluation results to file"""
        # Create results directory
        results_dir = os.path.join(self.config.paths['output_root'], 'evaluation_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Save numerical results
        results_file = os.path.join(results_dir, 'evaluation_results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save detailed predictions
        predictions_file = os.path.join(results_dir, 'predictions.json')
        with open(predictions_file, 'w') as f:
            json.dump(predictions, f, indent=2, default=str)
        
        print(f"💾 Results saved to {results_dir}")
    
    def analyze_results(self, predictions: List[Dict]) -> Dict:
        """
        Analyze prediction results and provide insights
        
        Args:
            predictions: List of predictions
            
        Returns:
            Analysis results
        """
        analysis = {}
        
        # Count total predictions
        total_predictions = sum(len(pred['proposals']) for pred in predictions)
        analysis['total_predictions'] = total_predictions
        analysis['total_videos'] = len(predictions)
        analysis['avg_predictions_per_video'] = total_predictions / len(predictions)
        
        # Analyze confidence distribution
        all_confidences = []
        for pred in predictions:
            for proposal in pred['proposals']:
                all_confidences.append(proposal['confidence'])
        
        if all_confidences:
            analysis['confidence_stats'] = {
                'mean': np.mean(all_confidences),
                'std': np.std(all_confidences),
                'min': np.min(all_confidences),
                'max': np.max(all_confidences),
                'median': np.median(all_confidences)
            }
        
        # Analyze duration distribution
        all_durations = []
        for pred in predictions:
            for proposal in pred['proposals']:
                duration = proposal['end_time'] - proposal['start_time']
                all_durations.append(duration)
        
        if all_durations:
            analysis['duration_stats'] = {
                'mean': np.mean(all_durations),
                'std': np.std(all_durations),
                'min': np.min(all_durations),
                'max': np.max(all_durations),
                'median': np.median(all_durations)
            }
        
        return analysis


def test_evaluator():
    """Test the BMN evaluator with dummy data"""
    print("🧪 Testing BMN Evaluator...")
    
    # Create dummy config
    class DummyConfig:
        def __init__(self):
            self.dataset = {'name': 'thumos14'}
            self.paths = {'output_root': './test_results'}
    
    config = DummyConfig()
    evaluator = BMNEvaluator(config)
    
    # Create dummy predictions
    dummy_predictions = [
        {
            'video_name': 'video_001',
            'proposals': [
                {'start_time': 10, 'end_time': 20, 'confidence': 0.9},
                {'start_time': 30, 'end_time': 45, 'confidence': 0.8}
            ],
            'duration': 100
        },
        {
            'video_name': 'video_002',
            'proposals': [
                {'start_time': 5, 'end_time': 15, 'confidence': 0.7},
                {'start_time': 25, 'end_time': 40, 'confidence': 0.6}
            ],
            'duration': 80
        }
    ]
    
    # Test analysis
    analysis = evaluator.analyze_results(dummy_predictions)
    print("📊 Analysis results:")
    for key, value in analysis.items():
        print(f"   {key}: {value}")
    
    print("✅ Evaluator test completed!")


if __name__ == "__main__":
    test_evaluator()
