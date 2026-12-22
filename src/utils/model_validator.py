"""Checks of the model outputs and of the dataset format."""

import torch
import logging
import numpy as np
from typing import Tuple


def validate_model_architecture(model, bucket_size: int, img_size: int,
                                num_classes: int, device: str = 'cpu') -> Tuple[bool, str]:
    """Check the forward pass: output keys, shapes and finite values. Returns (ok, message)."""
    model = model.to(device)
    model.eval()
    batch_size = 2
    input_type = getattr(model, 'input_type', 'bucket')

    if input_type == 'bucket':
        x = torch.randn(batch_size, bucket_size).to(device)
    elif input_type == 'image':
        x = torch.randn(batch_size, 1, img_size, img_size).to(device)
    else:
        return False, f"Unknown input type: {input_type}"

    try:
        with torch.no_grad():
            output = model(x)

        if not isinstance(output, dict):
            return False, "Model output must be a dict"

        if 'logits' not in output:
            return False, "Output dict must contain the 'logits' key"

        logits = output['logits']
        # one channel for a single class
        expected_channels = num_classes if num_classes > 1 else 1
        expected_shape = (batch_size, expected_channels, img_size, img_size)
        if logits.shape != expected_shape:
            return False, f"Wrong logits shape: expected {expected_shape}, got {tuple(logits.shape)}"

        if torch.isnan(logits).any():
            return False, "Output contains NaN"
        if torch.isinf(logits).any():
            return False, "Output contains Inf"

        if 'aux_recon' in output and output['aux_recon'] is not None:
            aux = output['aux_recon']
            expected_aux_shape = (batch_size, 1, img_size, img_size)
            if aux.shape != expected_aux_shape:
                return False, f"Wrong auxiliary output shape: expected {expected_aux_shape}, got {tuple(aux.shape)}"
            # aux output should stay near [0,1]
            if aux.min() < -0.1 or aux.max() > 1.1:
                logging.warning(f"Auxiliary output range is off: [{aux.min():.2f}, {aux.max():.2f}]")

        return True, "Model validation passed"

    except Exception as e:
        return False, f"Model forward pass failed: {str(e)}"


def validate_dataset(dataset, num_samples: int = 5) -> Tuple[bool, str]:
    """Check the fields and shapes of the first num_samples samples. Returns (ok, message)."""
    try:
        num_samples = min(num_samples, len(dataset))
        for i in range(num_samples):
            sample = dataset[i]
            # 'bucket' is present only when the dataset computes it on the CPU; the shipped configs set
            # bucket_on_gpu=true.
            required = ['image', 'mask'] + (['bucket'] if getattr(dataset, 'compute_bucket', False) else [])
            for key in required:
                if key not in sample:
                    return False, f"Sample is missing key: {key}"

            image = sample['image']
            mask = sample['mask']

            if not isinstance(image, (np.ndarray, torch.Tensor)):
                return False, f"Wrong image type: {type(image)}"
            if not isinstance(mask, (np.ndarray, torch.Tensor)):
                return False, f"Wrong mask type: {type(mask)}"

            if 'bucket' in sample:
                bucket = sample['bucket']
                if not isinstance(bucket, (np.ndarray, torch.Tensor)):
                    return False, f"Wrong bucket type: {type(bucket)}"
                # (M,)
                if len(bucket.shape) != 1:
                    return False, f"Wrong bucket dimensions: {bucket.shape}"
            # (C, H, W)
            if len(image.shape) != 3:
                return False, f"Wrong image dimensions: {image.shape}"
            # (H, W)
            if len(mask.shape) != 2:
                return False, f"Wrong mask dimensions: {mask.shape}"

        return True, f"Dataset validation passed ({num_samples} samples checked)"
    except Exception as e:
        return False, f"Dataset validation failed: {str(e)}"