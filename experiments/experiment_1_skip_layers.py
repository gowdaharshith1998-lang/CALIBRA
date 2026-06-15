"""
Experiment 1: Skip middle layers entirely.

Hypothesis: Layers 4-29 each contribute <2% delta to residual norm.
If individual contributions are small, maybe we can skip them.
If cumulative effect matters, output will be garbage.

This is the brutal test. We're either right or very wrong.
"""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading model...")
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
model.eval()

# Save the original layers
original_layers = list(model.model.layers)
n_original = len(original_layers)
print(f"Original model: {n_original} layers\n")

# Define our skip configurations to test
skip_configs = [
    ("baseline (no skip)", list(range(n_original))),  # all 32 layers
    ("skip layers 13-26", [i for i in range(n_original) if i not in range(13, 27)]),
    ("skip layers 8-26", [i for i in range(n_original) if i not in range(8, 27)]),
    ("skip layers 4-29 (extreme)", [i for i in range(n_original) if i not in range(4, 30)]),
]

prompt = "The capital of France is"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

results = []

for config_name, layer_indices in skip_configs:
    # Replace the model's layers with only the selected ones
    selected_layers = torch.nn.ModuleList([original_layers[i] for i in layer_indices])
    model.model.layers = selected_layers

    print(f"\n{'=' * 70}")
    print(f"Config: {config_name}")
    print(f"Active layers: {len(layer_indices)}/{n_original}")
    print(f"Layer indices: {layer_indices}")
    print(f"{'=' * 70}")

    inputs = tokenizer(text, return_tensors="pt")

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    elapsed = time.time() - start

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
    n_tokens = outputs.shape[1] - inputs.input_ids.shape[1]
    speed = n_tokens / elapsed if elapsed > 0 else 0

    print(f"\nGenerated ({n_tokens} tokens, {elapsed:.1f}s, {speed:.1f} tok/s):")
    print(f"  '{response}'")

    results.append(
        {
            "config": config_name,
            "n_layers": len(layer_indices),
            "tokens": n_tokens,
            "time": elapsed,
            "speed": speed,
            "output": response,
        }
    )

# Restore original layers
model.model.layers = torch.nn.ModuleList(original_layers)

# Summary
print(f"\n{'=' * 70}")
print("SUMMARY")
print(f"{'=' * 70}")
print(f"{'Config':<32}{'Layers':<10}{'Speed':<15}{'Quality (you decide)':<20}")
print(f"{'-' * 70}")
for r in results:
    print(f"{r['config']:<32}{r['n_layers']:<10}{r['speed']:.1f} tok/s     '{r['output'][:40]}...'")

print("\nRead the outputs. The brutal question:")
print("  - At what skip level does quality fall apart?")
print("  - Where's the sweet spot of skip vs quality?")
