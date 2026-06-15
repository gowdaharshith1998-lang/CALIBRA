"""
Measure layer-to-layer predictability in SmolLM2-360M.

Each transformer layer's output is mostly similar to the previous layer's
output. The brain only computes when surprised. We measure how predictable
each layer is to know where prediction can skip computation.

High similarity = high predictability = candidate for predictive skipping.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading model...")
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
model.eval()
print("Loaded.\n")

# Capture every transformer layer's output
layer_outputs = {}


def capture_hook(name):
    def fn(module, input, output):
        if isinstance(output, tuple):
            output = output[0]
        layer_outputs[name] = output.detach().clone()

    return fn


hooks = []
for i, layer in enumerate(model.model.layers):
    h = layer.register_forward_hook(capture_hook(f"layer_{i}"))
    hooks.append(h)

test_prompts = [
    "The human brain is fascinating because",
    "In computer science, the most important algorithm",
    "When I think about the future of artificial intelligence",
    "The biggest unsolved problem in physics is",
    "Predictive coding theory proposes that",
]

n_layers = len(model.model.layers)
all_similarities = {i: [] for i in range(n_layers - 1)}

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        _ = model(**inputs)
    for i in range(n_layers - 1):
        a = layer_outputs[f"layer_{i}"].squeeze(0)
        b = layer_outputs[f"layer_{i + 1}"].squeeze(0)
        sim = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        all_similarities[i].append(sim)

avg_similarities = {i: sum(v) / len(v) for i, v in all_similarities.items()}

print("=" * 75)
print(f"{'Layer pair':<20} {'Cosine sim':<15} {'Novelty':<15} {'Predictable?':<10}")
print("=" * 75)

high_pred = 0
for i in range(n_layers - 1):
    sim = avg_similarities[i]
    novelty = 1 - sim
    if sim > 0.95:
        verdict = "YES (skip candidate)"
        high_pred += 1
    elif sim > 0.85:
        verdict = "partial"
    else:
        verdict = "no (compute fully)"
    print(f"layer {i:>2} -> {i + 1:<5}  {sim:>.4f}         {novelty:>.4f}         {verdict}")

print("=" * 75)
print(f"\nLayers with >95% similarity: {high_pred}/{n_layers - 1}")
print(f"Theoretical compute reduction if we skip these: ~{high_pred / (n_layers - 1) * 100:.0f}%")
print("\nReal savings will be lower because some predictions will be wrong")
print("and need full computation. But this tells us the upper bound.")

for h in hooks:
    h.remove()
