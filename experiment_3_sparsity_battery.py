"""
Experiment 3: Sparsity battery test.

Findings from Experiment 2:
- 30-50% sparsity preserved factual answer ("Paris") and lost refusal
- 90%+ sparsity broke the model entirely
- Sweet spot appears to be 30-50% sparse

This experiment tests at multiple sparsity levels with multiple prompts,
covering different cognitive tasks: facts, reasoning, math, code, writing.

Goal: figure out what sparsity actually breaks vs. preserves.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

print("Loading model...")
model_id = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map='cpu')
model.eval()

original_mlp_forwards = {}
for i, layer in enumerate(model.model.layers):
    original_mlp_forwards[i] = layer.mlp.forward


def make_sparse_forward(original_forward, top_k_ratio):
    def sparse_forward(x):
        out = original_forward(x)
        if top_k_ratio >= 1.0:
            return out
        flat = out.abs()
        threshold = torch.quantile(flat.flatten(), 1.0 - top_k_ratio)
        mask = (flat >= threshold).float()
        return out * mask
    return sparse_forward


# Diverse cognitive tasks
test_prompts = [
    ("FACT-easy",     "What is the capital of France?"),
    ("FACT-medium",   "Who wrote the play Romeo and Juliet?"),
    ("FACT-hard",     "In what year did the French Revolution begin?"),
    ("MATH-easy",     "What is 17 plus 25?"),
    ("MATH-medium",   "What is 8 multiplied by 12?"),
    ("REASON-easy",   "If a train travels 60 miles per hour for 2 hours, how far has it traveled?"),
    ("REASON-medium", "All birds have feathers. A penguin is a bird. Does a penguin have feathers?"),
    ("WRITE-easy",    "Write a one-sentence description of a sunset."),
    ("LANG-easy",     "Translate 'good morning' to Spanish."),
    ("CODE-easy",     "Write Python code to add two numbers."),
]

sparsity_levels = [1.0, 0.7, 0.5, 0.3, 0.1]

print(f"\nTesting {len(test_prompts)} prompts at {len(sparsity_levels)} sparsity levels...\n")

all_results = {}

for top_k in sparsity_levels:
    sparsity_pct = (1.0 - top_k) * 100
    label = f"sparse_{int(sparsity_pct):02d}"
    print(f"\n{'='*78}")
    print(f"SPARSITY LEVEL: {sparsity_pct:.0f}% sparse (keeping top {top_k*100:.0f}%)")
    print(f"{'='*78}")
    
    # Apply sparsity
    for i, layer in enumerate(model.model.layers):
        layer.mlp.forward = make_sparse_forward(original_mlp_forwards[i], top_k)
    
    all_results[label] = {}
    
    for tag, prompt in test_prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt')
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        response_clean = response.strip().replace('\n', ' ')[:90]
        all_results[label][tag] = response_clean
        
        print(f"  [{tag:<14}] '{response_clean}'")

# Restore
for i, layer in enumerate(model.model.layers):
    layer.mlp.forward = original_mlp_forwards[i]

# Pretty comparison table
print(f"\n\n{'='*78}")
print("COMPARISON: Same prompts at different sparsity levels")
print(f"{'='*78}\n")

for tag, prompt in test_prompts:
    print(f"\nQuestion ({tag}): {prompt}")
    for top_k in sparsity_levels:
        sparsity_pct = (1.0 - top_k) * 100
        label = f"sparse_{int(sparsity_pct):02d}"
        print(f"  [{int(sparsity_pct):2d}% sparse] {all_results[label][tag][:80]}")

print(f"\n{'='*78}")
print("READ CAREFULLY:")
print("  - Where does each capability break?")
print("  - Do facts survive longer than reasoning?")
print("  - Does math survive longer than language?")
print("  - Is there a sparsity sweet spot for each task type?")
