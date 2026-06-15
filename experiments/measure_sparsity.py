"""
Measure activation sparsity in SmolLM2-360M.

The brain is ~98% sparse - only 1-2% of neurons fire at any moment.
Transformers are typically dense - most activations are non-zero.
This script measures how much natural sparsity exists in our model.
"""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading model...")
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
model.eval()
print("Loaded.\n")

# Hook into the model to capture activations
activations = {}


def hook(name):
    def fn(module, input, output):
        # Capture activation tensor
        if isinstance(output, tuple):
            output = output[0]
        activations[name] = output.detach()

    return fn


# Register hooks on the MLP layers (where most computation happens)
hooks = []
for i, layer in enumerate(model.model.layers):
    h = layer.mlp.register_forward_hook(hook(f"layer_{i}_mlp"))
    hooks.append(h)

# Run a forward pass
prompt = "The human brain is fascinating because"
inputs = tokenizer(prompt, return_tensors="pt")

print(f"Running forward pass on: '{prompt}'\n")
start = time.time()
with torch.no_grad():
    outputs = model(**inputs)
elapsed = time.time() - start
print(f"Forward pass: {elapsed:.2f}s\n")

# Analyze sparsity at different thresholds
print("=" * 70)
print(f"{'Layer':<15} {'Shape':<25} {'~0 (<1e-3)':<15} {'~0 (<1e-2)':<15}")
print("=" * 70)

total_near_zero_strict = 0
total_near_zero_loose = 0
total_elements = 0

for name, act in activations.items():
    # Count "effectively zero" activations at two thresholds
    near_zero_strict = (act.abs() < 1e-3).float().mean().item() * 100
    near_zero_loose = (act.abs() < 1e-2).float().mean().item() * 100

    total_near_zero_strict += (act.abs() < 1e-3).sum().item()
    total_near_zero_loose += (act.abs() < 1e-2).sum().item()
    total_elements += act.numel()

    print(
        f"{name:<15} {str(list(act.shape)):<25} {near_zero_strict:>6.1f}%        {near_zero_loose:>6.1f}%"
    )

# Cleanup hooks
for h in hooks:
    h.remove()

print("=" * 70)
print("\nOVERALL ACTIVATION SPARSITY:")
print(f"  Strict (|x| < 0.001): {100 * total_near_zero_strict / total_elements:.1f}%")
print(f"  Loose  (|x| < 0.01):  {100 * total_near_zero_loose / total_elements:.1f}%")
print("\nFor comparison:")
print("  Human brain: ~98% sparse")
print("  Dense transformer: ~0-10% naturally sparse")
print("  MoE models: ~90-95% sparse (by design)")
print("\nThe gap between current model sparsity and brain sparsity")
print("is the territory we're exploring.")
