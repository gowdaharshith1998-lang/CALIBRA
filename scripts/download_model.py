import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Downloading SmolLM2-360M-Instruct...")
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
print("Tokenizer downloaded.")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    device_map="cpu",
)
print("Model downloaded and loaded.")

n_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {n_params:,}")
print(f"Approximate RAM usage: {n_params * 4 / 1024 / 1024:.0f} MB")
