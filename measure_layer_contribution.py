"""
The previous measurement was ambiguous. Cosine similarity of 1.0 between
consecutive layer outputs probably means the residual stream dominates.

This script measures how much each layer ACTUALLY contributes vs the residual.
We compare:
  - output_of_layer_N (the residual sum)
  - delta added by layer N (what layer N specifically computed)

If deltas are small relative to residual, layers are doing little new work.
If deltas are large, each layer is adding meaningful computation.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F

print("Loading model...")
model_id = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map='cpu')
model.eval()
print("Loaded.\n")

# Capture both the input and output of each layer
layer_inputs = {}
layer_outputs = {}

def capture_io(idx):
    def fn(module, input, output):
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(input, tuple):
            input = input[0]
        layer_inputs[idx] = input.detach().clone()
        layer_outputs[idx] = output.detach().clone()
    return fn

hooks = []
for i, layer in enumerate(model.model.layers):
    h = layer.register_forward_hook(capture_io(i))
    hooks.append(h)

prompt = "The human brain is fascinating because"
inputs = tokenizer(prompt, return_tensors='pt')

with torch.no_grad():
    _ = model(**inputs)

n_layers = len(model.model.layers)
print("=" * 80)
print(f"{'Layer':<8} {'Residual norm':<18} {'Delta norm':<18} {'Delta/Residual':<20}")
print("=" * 80)

for i in range(n_layers):
    residual = layer_inputs[i].squeeze(0)
    output = layer_outputs[i].squeeze(0)
    delta = output - residual  # what THIS layer actually added
    
    res_norm = residual.norm().item()
    delta_norm = delta.norm().item()
    ratio = delta_norm / (res_norm + 1e-8)
    
    importance = "DOMINANT" if ratio > 0.5 else ("important" if ratio > 0.1 else ("minor" if ratio > 0.01 else "negligible"))
    print(f"layer {i:<3}{res_norm:<18.4f}{delta_norm:<18.4f}{ratio:<10.4f} {importance}")

print("=" * 80)
print("\nINTERPRETATION:")
print("  ratio > 0.5  = layer fundamentally changes representation")
print("  ratio 0.1-0.5 = layer contributes meaningful refinement")
print("  ratio 0.01-0.1 = layer contributes minor adjustment")
print("  ratio < 0.01 = layer is essentially a no-op, candidate for skip")

for h in hooks:
    h.remove()
