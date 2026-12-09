"""Inference helpers for consistent generation and the unmodified visual baseline."""
import torch


def extract_generated_tokens(output_ids,input_ids):
    if output_ids.ndim!=2 or input_ids.ndim!=2 or output_ids.shape[0]!=input_ids.shape[0]:
        raise ValueError('Expected batched token ID tensors')
    length=input_ids.shape[1]
    if output_ids.shape[1]>=length and torch.equal(output_ids[:,:length],input_ids):
        return output_ids[:,length:]
    return output_ids


def disable_maa_adapters(vision_tower):
    removed=0
    for layer in vision_tower.vision_tower.vision_model.encoder.layers:
        if not hasattr(layer,'maa_adapter'):continue
        if not hasattr(layer,'_maa_original_forward'):
            raise RuntimeError('Cannot restore original CLIP layer forward')
        layer.forward=layer._maa_original_forward
        del layer._maa_original_forward
        del layer.maa_adapter
        removed+=1
    if not removed:raise RuntimeError('No injected adapters were found for the base-model control')
    return removed
