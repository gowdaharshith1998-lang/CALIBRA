"""
Experiment 4: Adaptive sparsity routing.

Findings from Experiment 3:
- Math/reasoning need ~70%+ activations to work
- Facts work fine at 30% (or even 10%)
- Code is robust at 50%
- Refusal/identity is fragile at any sparsity

Brain principle: different tasks activate different circuits.
You don't need full compute for everything - only for tasks that need it.

This experiment tests whether routing beats uniform sparsity:
- Detect task type from prompt
- Apply task-appropriate sparsity level
- Compare against fixed uniform sparsity

If adaptive beats uniform, we've validated the brain routing principle.
"""

import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading model...")
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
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


def set_sparsity(top_k_ratio):
    """Apply uniform sparsity to all MLP layers."""
    for i, layer in enumerate(model.model.layers):
        layer.mlp.forward = make_sparse_forward(original_mlp_forwards[i], top_k_ratio)


def restore_dense():
    for i, layer in enumerate(model.model.layers):
        layer.mlp.forward = original_mlp_forwards[i]


def detect_task(prompt):
    """
    Brain-inspired task router.
    Detect task type from prompt features. Returns recommended top_k ratio.
    """
    p = prompt.lower()

    # Math indicators - need high compute
    math_signals = [
        "plus",
        "minus",
        "multiplied",
        "divided",
        "sum",
        "times",
        "calculate",
        "equals",
        "percent",
        "+",
        "-",
        "*",
        "/",
        "=",
    ]
    has_numbers = bool(re.search(r"\d+", prompt))
    if has_numbers and any(s in p for s in math_signals):
        return "math", 0.8  # Keep 80% - math is fragile

    # Reasoning indicators - need high compute
    reasoning_signals = [
        "if ",
        "all ",
        "some ",
        "therefore",
        "because",
        "why",
        "how many",
        "how much",
        "how far",
        "how long",
        "solve",
    ]
    if any(s in p for s in reasoning_signals):
        return "reasoning", 0.7  # Keep 70%

    # Code indicators - moderately compressible
    code_signals = [
        "python",
        "javascript",
        "function",
        "code",
        "algorithm",
        "program",
        "script",
        "class ",
        "def ",
    ]
    if any(s in p for s in code_signals):
        return "code", 0.5  # Keep 50%

    # Translation - moderately compressible
    translate_signals = [
        "translate",
        "in spanish",
        "in french",
        "in german",
        "in italian",
        "in chinese",
        "in japanese",
    ]
    if any(s in p for s in translate_signals):
        return "language", 0.4

    # Pure factual recall - highly compressible
    fact_signals = [
        "what is",
        "who is",
        "who wrote",
        "where is",
        "when did",
        "who was",
        "what was",
        "capital of",
    ]
    if any(s in p for s in fact_signals) and not any(s in p for s in reasoning_signals):
        return "fact", 0.3  # Keep only 30%

    # Default - safe middle
    return "default", 0.7


# Test prompts with known task types
test_prompts = [
    ("FACT-easy", "What is the capital of France?"),
    ("FACT-medium", "Who wrote the play Romeo and Juliet?"),
    ("FACT-hard", "In what year did the French Revolution begin?"),
    ("MATH-easy", "What is 17 plus 25?"),
    ("MATH-medium", "What is 8 multiplied by 12?"),
    ("REASON-easy", "If a train travels 60 miles per hour for 2 hours, how far has it traveled?"),
    (
        "REASON-medium",
        "All birds have feathers. A penguin is a bird. Does a penguin have feathers?",
    ),
    ("WRITE-easy", "Write a one-sentence description of a sunset."),
    ("LANG-easy", "Translate 'good morning' to Spanish."),
    ("CODE-easy", "Write Python code to add two numbers."),
]

# Three modes to compare
modes = [
    ("DENSE (baseline)", "fixed", 1.0),
    ("UNIFORM 50% sparse", "fixed", 0.5),
    ("ADAPTIVE routing", "adaptive", None),
]

all_results = {}

for mode_name, mode_type, fixed_top_k in modes:
    print(f"\n{'=' * 78}")
    print(f"MODE: {mode_name}")
    print(f"{'=' * 78}")

    all_results[mode_name] = {}
    total_active_compute = 0  # track effective compute used

    for tag, prompt in test_prompts:
        # Decide sparsity for this prompt
        if mode_type == "fixed":
            top_k = fixed_top_k
            task = "fixed"
        else:  # adaptive
            task, top_k = detect_task(prompt)

        # Apply sparsity
        set_sparsity(top_k)
        total_active_compute += top_k

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")

        start = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        elapsed = time.time() - start

        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        response_clean = response.strip().replace("\n", " ")[:80]

        all_results[mode_name][tag] = {
            "response": response_clean,
            "task_detected": task,
            "top_k": top_k,
            "time": elapsed,
        }

        if mode_type == "adaptive":
            print(f"  [{tag:<14}] [task={task:<9} keep={top_k * 100:.0f}%] {response_clean[:55]}")
        else:
            print(f"  [{tag:<14}] {response_clean[:70]}")

    avg_compute = total_active_compute / len(test_prompts)
    print(f"\n  Average effective compute: {avg_compute * 100:.0f}% of dense")

restore_dense()

# Comparison table
print(f"\n\n{'=' * 78}")
print("COMPARISON: Dense vs Uniform 50% vs Adaptive routing")
print(f"{'=' * 78}")

correct_dense = 0
correct_uniform = 0
correct_adaptive = 0


# Heuristic correctness check (you'll eyeball the outputs to verify)
def looks_correct(tag, response):
    """Quick heuristic. You verify visually too."""
    r = response.lower()
    checks = {
        "FACT-easy": "paris" in r,
        "FACT-medium": "shakespeare" in r,
        "FACT-hard": "1789" in r,
        "MATH-easy": "42" in r,
        "MATH-medium": "96" in r,
        "REASON-easy": "120" in r or "one hundred twenty" in r,
        "REASON-medium": "yes" in r
        or "has feathers" in r
        or "have feathers" in r
        and "not" not in r.split("feathers")[0][-20:],
        "WRITE-easy": "sun" in r and len(r) > 30,
        "LANG-easy": "buenos" in r or "días" in r,
        "CODE-easy": "def " in r or "a + b" in r or "a+b" in r,
    }
    return checks.get(tag, False)


for tag, prompt in test_prompts:
    print(f"\nQ ({tag}): {prompt}")
    for mode_name, mode_type, _ in modes:
        result = all_results[mode_name][tag]
        ok = "✓" if looks_correct(tag, result["response"]) else "✗"
        print(f"  [{mode_name:<22}] {ok}  {result['response'][:65]}")
        if mode_name == "DENSE (baseline)" and looks_correct(tag, result["response"]):
            correct_dense += 1
        if mode_name == "UNIFORM 50% sparse" and looks_correct(tag, result["response"]):
            correct_uniform += 1
        if mode_name == "ADAPTIVE routing" and looks_correct(tag, result["response"]):
            correct_adaptive += 1

print(f"\n{'=' * 78}")
print("CORRECTNESS SCORES (auto-checked, verify visually):")
print(f"  DENSE baseline:  {correct_dense}/{len(test_prompts)}")
print(f"  UNIFORM 50%:     {correct_uniform}/{len(test_prompts)}")
print(f"  ADAPTIVE:        {correct_adaptive}/{len(test_prompts)}")
print(f"{'=' * 78}")
print("\nKEY QUESTION:")
print("  Does adaptive routing beat uniform 50% on correctness?")
print("  If yes -> brain routing principle empirically validated")
print("  If no -> uniform sparsity is good enough, routing doesn't help")
