"""
Experiment 2: Within-layer sparsity.

Lesson from Experiment 1: can't skip layers. Each does small but essential work.

New hypothesis: within each layer, most neurons are inactive. The brain fires
~2% of neurons at any moment. Maybe we can keep all layers but only compute
on the top-k% most-active neurons in each MLP.

This is what actually models brain sparsity correctly.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F
import time

print("Loading model...")
model_id = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map='cpu')
model.eval()

# Capture original MLP forward methods
original_mlp_forwards = {}
for i, layer in enumerate(model.model.layers):
    original_mlp_forwards[i] = layer.mlp.forward


def make_sparse_forward(original_forward, top_k_ratio):
    """Wrap MLP forward to keep only top-k% activations."""
    def sparse_forward(x):
        # Compute the full MLP output
        out = original_forward(x)
        
        if top_k_ratio >= 1.0:
            return out
        
        # Find top-k by absolute value, zero out the rest
        # This simulates "only the most active neurons fire"
        flat = out.abs()
        threshold = torch.quantile(flat.flatten(), 1.0 - top_k_ratio)
        mask = (flat >= threshold).float()
        return out * mask
    
    return sparse_forward


prompt = "The capital of France is"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# Test different sparsity levels
configs = [
    ("baseline (100% dense)", 1.0),
    ("90% kept (10% sparse)", 0.9),
    ("70% kept (30% sparse)", 0.7),
    ("50% kept (50% sparse)", 0.5),
    ("30% kept (70% sparse)", 0.3),
    ("10% kept (90% sparse)", 0.1),
    ("2% kept (98% sparse, brain-like)", 0.02),
]

results = []

for config_name, top_k in configs:
    # Apply sparse forward to all MLP layers
    for i, layer in enumerate(model.model.layers):
        layer.mlp.forward = make_sparse_forward(original_mlp_forwards[i], top_k)
    
    print(f"\n{'='*70}")
    print(f"Config: {config_name}")
    print(f"Keeping top {top_k*100:.0f}% of MLP activations per layer")
    print(f"{'='*70}")
    
    inputs = tokenizer(text, return_tensors='pt')
    
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    elapsed = time.time() - start
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    n_tokens = outputs.shape[1] - inputs.input_ids.shape[1]
    speed = n_tokens / elapsed if elapsed > 0 else 0
    
    print(f"\nGenerated ({n_tokens} tokens, {elapsed:.1f}s, {speed:.1f} tok/s):")
    print(f"  '{response}'")
    
    results.append({
        'config': config_name,
        'top_k': top_k,
        'speed': speed,
        'output': response,
    })

# Restore original forwards
for i, layer in enumerate(model.model.layers):
    layer.mlp.forward = original_mlp_forwards[i]

print(f"\n{'='*70}")
print("SUMMARY: Within-Layer Sparsity")
print(f"{'='*70}")
for r in results:
    snippet = r['output'][:50].replace('\n', ' ')
    print(f"  {r['config']:<40}{r['speed']:>5.1f} tok/s  '{snippet}...'")

print("\nThe key question:")
print("  Brain runs at ~98% sparse. At what point does our model break?")
print("  If 50% sparse still works, that's a 2x compute reduction with no loss.")
print("  If 90% sparse still works, that's a real brain-inspired result.")
