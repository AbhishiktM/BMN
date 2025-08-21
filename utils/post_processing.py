#!/usr/bin/env python3
"""
Post-processing utilities for BMN
Includes proposal generation and NMS
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
import torch.nn.functional as F

def generate_proposals(predictions: Dict[str, torch.Tensor], 
                      confidence_threshold: float = 0.5,
                      max_proposals: int = 1000,
                      temporal_scale: int = 100) -> List[Dict]:
    """
    Generate action proposals from BMN predictions
    
    Args:
        predictions: BMN model predictions containing:
            - start_probs: [B, 1, T] - Start boundary probabilities
            - end_probs: [B, 1, T] - End boundary probabilities
            - bm_confidence_map: [B, 2, D, T] - BM confidence map
        confidence_threshold: Minimum confidence threshold
        max_proposals: Maximum number of proposals to generate
        temporal_scale: Temporal scale of the input
        
    Returns:
        List of proposal dictionaries for each batch
    """
    start_probs = predictions['start_probs']  # [B, 1, T]
    end_probs = predictions['end_probs']      # [B, 1, T]
    bm_confidence_map = predictions['bm_confidence_map']  # [B, 2, D, T]
    
    batch_size = start_probs.shape[0]
    max_duration = bm_confidence_map.shape[2]
    
    all_proposals = []
    
    for b in range(batch_size):
        # Get predictions for this batch
        start_prob = start_probs[b, 0].cpu().numpy()  # [T]
        end_prob = end_probs[b, 0].cpu().numpy()      # [T]
        bm_cls_conf = torch.sigmoid(bm_confidence_map[b, 0]).cpu().numpy()  # [D, T]
        bm_reg_conf = torch.sigmoid(bm_confidence_map[b, 1]).cpu().numpy()  # [D, T]
        
        batch_proposals = []
        
        # Find boundary candidates
        start_candidates = find_boundary_candidates(start_prob, confidence_threshold)
        end_candidates = find_boundary_candidates(end_prob, confidence_threshold)
        
        print(f"📊 Batch {b}: Found {len(start_candidates)} start and {len(end_candidates)} end candidates")
        
        # Generate proposals by matching start and end boundaries
        for start_idx in start_candidates:
            for end_idx in end_candidates:
                if end_idx <= start_idx:
                    continue
                
                duration = end_idx - start_idx
                if duration >= max_duration or duration < 1:
                    continue
                
                # Get confidence from BM confidence map
                if start_idx < bm_cls_conf.shape[1]:
                    bm_cls_score = bm_cls_conf[duration, start_idx]
                    bm_reg_score = bm_reg_conf[duration, start_idx]
                    
                    # Combine confidences as in BMN paper
                    final_confidence = (
                        start_prob[start_idx] * 
                        end_prob[end_idx] * 
                        np.sqrt(bm_cls_score * bm_reg_score)
                    )
                    
                    if final_confidence >= confidence_threshold:
                        batch_proposals.append({
                            'start_time': start_idx / temporal_scale,
                            'end_time': end_idx / temporal_scale,
                            'duration': duration / temporal_scale,
                            'confidence': final_confidence,
                            'start_prob': start_prob[start_idx],
                            'end_prob': end_prob[end_idx],
                            'bm_cls_conf': bm_cls_score,
                            'bm_reg_conf': bm_reg_score
                        })
        
        # Sort by confidence and keep top proposals
        batch_proposals = sorted(
            batch_proposals, 
            key=lambda x: x['confidence'], 
            reverse=True
        )[:max_proposals]
        
        print(f"✅ Generated {len(batch_proposals)} proposals for batch {b}")
        all_proposals.append(batch_proposals)
    
    return all_proposals


def find_boundary_candidates(prob_sequence: np.ndarray, 
                           threshold: float = 0.5) -> List[int]:
    """
    Find boundary candidates from probability sequence
    
    Args:
        prob_sequence: Probability sequence [T]
        threshold: Minimum probability threshold
        
    Returns:
        List of candidate indices
    """
    candidates = []
    
    # Method 1: Threshold-based detection
    high_prob_indices = np.where(prob_sequence > threshold)[0]
    candidates.extend(high_prob_indices.tolist())
    
    # Method 2: Peak detection
    max_prob = np.max(prob_sequence)
    peak_threshold = max(threshold, 0.5 * max_prob)
    
    for i in range(1, len(prob_sequence) - 1):
        if (prob_sequence[i] > peak_threshold and 
            prob_sequence[i] > prob_sequence[i-1] and 
            prob_sequence[i] > prob_sequence[i+1]):
            candidates.append(i)
    
    # Remove duplicates and sort
    candidates = sorted(list(set(candidates)))
    
    return candidates


def apply_nms(proposals: List[Dict], 
              nms_threshold: float = 0.7,
              method: str = 'soft') -> List[Dict]:
    """
    Apply Non-Maximum Suppression to proposals
    
    Args:
        proposals: List of proposal dictionaries
        nms_threshold: IoU threshold for NMS
        method: 'soft' or 'hard' NMS
        
    Returns:
        Filtered proposals after NMS
    """
    if not proposals:
        return proposals
    
    # Sort proposals by confidence
    proposals = sorted(proposals, key=lambda x: x['confidence'], reverse=True)
    
    if method == 'soft':
        return soft_nms(proposals, nms_threshold)
    else:
        return hard_nms(proposals, nms_threshold)


def soft_nms(proposals: List[Dict], 
             nms_threshold: float = 0.7,
             sigma: float = 0.5) -> List[Dict]:
    """
    Apply Soft-NMS to proposals
    
    Args:
        proposals: List of proposal dictionaries
        nms_threshold: IoU threshold
        sigma: Gaussian parameter for soft NMS
        
    Returns:
        Proposals after soft NMS
    """
    if not proposals:
        return proposals
    
    # Convert to numpy arrays for easier processing
    starts = np.array([p['start_time'] for p in proposals])
    ends = np.array([p['end_time'] for p in proposals])
    scores = np.array([p['confidence'] for p in proposals])
    
    # Apply soft NMS
    for i in range(len(proposals)):
        if scores[i] == 0:  # Already suppressed
            continue
            
        # Calculate IoU with all other proposals
        for j in range(i + 1, len(proposals)):
            if scores[j] == 0:  # Already suppressed
                continue
            
            # Calculate temporal IoU
            iou = calculate_temporal_iou(
                (starts[i], ends[i]), 
                (starts[j], ends[j])
            )
            
            if iou > nms_threshold:
                # Apply soft suppression
                scores[j] = scores[j] * np.exp(-(iou * iou) / sigma)
    
    # Filter out proposals with very low scores
    min_score = 0.001
    filtered_proposals = []
    for i, proposal in enumerate(proposals):
        if scores[i] > min_score:
            proposal = proposal.copy()
            proposal['confidence'] = scores[i]
            filtered_proposals.append(proposal)
    
    # Sort by updated confidence
    filtered_proposals = sorted(
        filtered_proposals, 
        key=lambda x: x['confidence'], 
        reverse=True
    )
    
    return filtered_proposals


def hard_nms(proposals: List[Dict], 
             nms_threshold: float = 0.7) -> List[Dict]:
    """
    Apply Hard-NMS to proposals
    
    Args:
        proposals: List of proposal dictionaries
        nms_threshold: IoU threshold
        
    Returns:
        Proposals after hard NMS
    """
    if not proposals:
        return proposals
    
    # Sort by confidence
    proposals = sorted(proposals, key=lambda x: x['confidence'], reverse=True)
    
    keep = []
    while proposals:
        # Keep the highest confidence proposal
        current = proposals.pop(0)
        keep.append(current)
        
        # Remove proposals with high IoU
        remaining = []
        for proposal in proposals:
            iou = calculate_temporal_iou(
                (current['start_time'], current['end_time']),
                (proposal['start_time'], proposal['end_time'])
            )
            
            if iou <= nms_threshold:
                remaining.append(proposal)
        
        proposals = remaining
    
    return keep


def calculate_temporal_iou(proposal1: Tuple[float, float], 
                          proposal2: Tuple[float, float]) -> float:
    """
    Calculate temporal IoU between two proposals
    
    Args:
        proposal1: (start_time, end_time) of first proposal
        proposal2: (start_time, end_time) of second proposal
        
    Returns:
        Temporal IoU value
    """
    start1, end1 = proposal1
    start2, end2 = proposal2
    
    # Calculate intersection
    intersection_start = max(start1, start2)
    intersection_end = min(end1, end2)
    intersection = max(0, intersection_end - intersection_start)
    
    # Calculate union
    duration1 = end1 - start1
    duration2 = end2 - start2
    union = duration1 + duration2 - intersection
    
    # Calculate IoU
    if union == 0:
        return 0.0
    
    iou = intersection / union
    return iou


def decode_proposals(outputs: Dict[str, torch.Tensor],
                    video_duration: float,
                    confidence_threshold: float = 0.5,
                    nms_threshold: float = 0.7,
                    max_proposals: int = 1000) -> List[Dict]:
    """
    Complete pipeline to decode BMN outputs into final proposals
    
    Args:
        outputs: BMN model outputs
        video_duration: Duration of the video in seconds
        confidence_threshold: Minimum confidence for proposals
        nms_threshold: IoU threshold for NMS
        max_proposals: Maximum number of proposals
        
    Returns:
        List of final proposals
    """
    print("🔄 Starting proposal decoding pipeline...")
    
    # Generate initial proposals
    temporal_scale = outputs['start_probs'].shape[2]
    raw_proposals = generate_proposals(
        outputs, 
        confidence_threshold=confidence_threshold,
        max_proposals=max_proposals * 2,  # Generate more for NMS
        temporal_scale=temporal_scale
    )
    
    final_results = []
    
    for batch_idx, batch_proposals in enumerate(raw_proposals):
        print(f"📊 Processing batch {batch_idx} with {len(batch_proposals)} proposals")
        
        # Convert normalized times to actual seconds
        for proposal in batch_proposals:
            proposal['start_time'] *= video_duration
            proposal['end_time'] *= video_duration
            proposal['duration'] *= video_duration
        
        # Apply NMS
        filtered_proposals = apply_nms(
            batch_proposals, 
            nms_threshold=nms_threshold,
            method='soft'
        )
        
        # Keep top proposals
        filtered_proposals = filtered_proposals[:max_proposals]
        
        print(f"✅ Final proposals for batch {batch_idx}: {len(filtered_proposals)}")
        final_results.append(filtered_proposals)
    
    return final_results


def test_post_processing():
    """Test post-processing functions with dummy data"""
    print("🧪 Testing BMN post-processing...")
    
    # Create dummy BMN outputs
    batch_size = 2
    temporal_scale = 100
    max_duration = 64
    
    dummy_outputs = {
        'start_probs': torch.rand(batch_size, 1, temporal_scale),
        'end_probs': torch.rand(batch_size, 1, temporal_scale),
        'bm_confidence_map': torch.rand(batch_size, 2, max_duration, temporal_scale)
    }
    
    # Make some peaks more prominent
    dummy_outputs['start_probs'][0, 0, 20] = 0.9
    dummy_outputs['start_probs'][0, 0, 50] = 0.8
    dummy_outputs['end_probs'][0, 0, 35] = 0.9
    dummy_outputs['end_probs'][0, 0, 70] = 0.8
    
    # Test proposal generation
    proposals = generate_proposals(
        dummy_outputs,
        confidence_threshold=0.3,
        max_proposals=100
    )
    
    print(f"   Generated proposals: {[len(p) for p in proposals]}")
    
    # Test NMS
    if proposals[0]:
        nms_proposals = apply_nms(proposals[0], nms_threshold=0.5)
        print(f"   After NMS: {len(nms_proposals)} proposals")
    
    # Test complete pipeline
    final_proposals = decode_proposals(
        dummy_outputs,
        video_duration=120.0,  # 2 minutes
        confidence_threshold=0.3,
        nms_threshold=0.5
    )
    
    print(f"   Final results: {[len(p) for p in final_proposals]}")
    
    if final_proposals[0]:
        top_proposal = final_proposals[0][0]
        print(f"   Top proposal: {top_proposal['start_time']:.2f}s - {top_proposal['end_time']:.2f}s "
              f"(conf: {top_proposal['confidence']:.3f})")
    
    print("✅ Post-processing test completed!")


if __name__ == "__main__":
    test_post_processing()
