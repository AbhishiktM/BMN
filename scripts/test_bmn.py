#!/usr/bin/env python3
"""
Testing script for BMN
Comprehensive model testing and validation
"""

import torch
import numpy as np
import sys
import os
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bmn.bmn_model import BMN
from models.bmn.bmn_loss import BMNLoss
from utils.post_processing import generate_proposals, decode_proposals
from configs.bmn_config import get_config

def test_bmn_components():
    """Test individual BMN components"""
    print("🧪 Testing BMN Components...")
    
    # Test configuration
    config = get_config('thumos14')
    print(f"✅ Configuration loaded: {config.dataset['name']}")
    
    # Test model initialization
    model = BMN(**config.model)
    print(f"✅ Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size = 2
    input_dim = config.model['input_dim']
    temporal_scale = config.model['temporal_scale']
    
    dummy_input = torch.randn(batch_size, input_dim, temporal_scale)
    
    with torch.no_grad():
        outputs = model(dummy_input)
    
    print(f"✅ Forward pass successful:")
    print(f"   Start probs shape: {outputs['start_probs'].shape}")
    print(f"   End probs shape: {outputs['end_probs'].shape}")
    print(f"   BM confidence map shape: {outputs['bm_confidence_map'].shape}")
    
    # Test loss function
    criterion = BMNLoss(**config.loss)
    
    # Create dummy targets
    targets = {
        'start_labels': torch.rand(batch_size, 1, temporal_scale),
        'end_labels': torch.rand(batch_size, 1, temporal_scale),
        'bm_cls_labels': torch.rand(batch_size, 1, config.model['max_duration'], temporal_scale),
        'bm_reg_labels': torch.rand(batch_size, 1, config.model['max_duration'], temporal_scale)
    }
    
    losses = criterion(outputs, targets)
    print(f"✅ Loss computation successful:")
    print(f"   Total loss: {losses['total_loss'].item():.4f}")
    print(f"   TEM loss: {losses['tem_loss'].item():.4f}")
    print(f"   PEM cls loss: {losses['pem_cls_loss'].item():.4f}")
    print(f"   PEM reg loss: {losses['pem_reg_loss'].item():.4f}")
    
    # Test post-processing
    proposals = generate_proposals(
        outputs,
        confidence_threshold=0.3,
        max_proposals=100,
        temporal_scale=temporal_scale
    )
    
    print(f"✅ Post-processing successful:")
    print(f"   Generated {len(proposals)} batches of proposals")
    for i, batch_proposals in enumerate(proposals):
        print(f"   Batch {i}: {len(batch_proposals)} proposals")
    
    return True

def test_model_save_load():
    """Test model saving and loading"""
    print("\n🧪 Testing Model Save/Load...")
    
    config = get_config('thumos14')
    model = BMN(**config.model)
    
    # Save model
    test_path = "./test_bmn_model.pth"
    model.save_model(test_path, epoch=1, loss=0.5)
    
    # Load model
    loaded_model, info = BMN.load_model(test_path)
    
    print(f"✅ Model save/load successful:")
    print(f"   Loaded epoch: {info['epoch']}")
    print(f"   Loaded loss: {info['loss']}")
    
    # Verify models are identical
    original_params = list(model.parameters())
    loaded_params = list(loaded_model.parameters())
    
    params_match = all(torch.equal(p1, p2) for p1, p2 in zip(original_params, loaded_params))
    print(f"✅ Parameter matching: {params_match}")
    
    # Cleanup
    if os.path.exists(test_path):
        os.remove(test_path)
    config_path = test_path.replace('.pth', '_config.json')
    if os.path.exists(config_path):
        os.remove(config_path)
    
    return params_match

def test_memory_usage():
    """Test memory usage and efficiency"""
    print("\n🧪 Testing Memory Usage...")
    
    config = get_config('thumos14')
    model = BMN(**config.model)
    
    # Test different input sizes
    test_sizes = [
        (1, config.model['input_dim'], 50),
        (2, config.model['input_dim'], 100),
        (4, config.model['input_dim'], 200)
    ]
    
    for batch_size, input_dim, temporal_scale in test_sizes:
        dummy_input = torch.randn(batch_size, input_dim, temporal_scale)
        
        # Measure memory before
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            memory_before = torch.cuda.memory_allocated()
        
        with torch.no_grad():
            outputs = model(dummy_input)
        
        if torch.cuda.is_available():
            memory_after = torch.cuda.memory_allocated()
            memory_used = (memory_after - memory_before) / 1024**2  # MB
            print(f"   Input {dummy_input.shape}: {memory_used:.2f} MB")
        else:
            print(f"   Input {dummy_input.shape}: Processed successfully (CPU)")
    
    return True

def run_all_tests():
    """Run all BMN tests"""
    print("🚀 Starting BMN Comprehensive Testing")
    print("=" * 60)
    
    test_results = []
    
    try:
        # Test 1: Component testing
        result1 = test_bmn_components()
        test_results.append(("Component Testing", result1))
        
        # Test 2: Save/Load testing
        result2 = test_model_save_load()
        test_results.append(("Save/Load Testing", result2))
        
        # Test 3: Memory usage testing
        result3 = test_memory_usage()
        test_results.append(("Memory Usage Testing", result3))
        
    except Exception as e:
        print(f"❌ Test failed with error: {str(e)}")
        return False
    
    # Print results summary
    print("\n" + "=" * 60)
    print("📊 Test Results Summary:")
    
    all_passed = True
    for test_name, result in test_results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"   {test_name}: {status}")
        if not result:
            all_passed = False
    
    print(f"\n🎯 Overall Result: {'✅ ALL TESTS PASSED' if all_passed else '❌ SOME TESTS FAILED'}")
    print("=" * 60)
    
    return all_passed

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
