from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

model_id = 'HuggingFaceTB/SmolLM2-360M-Instruct'
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, device_map='cpu')
model.eval()
print("Loaded.\n")

prompt = "Explain predictive coding in neuroscience in one paragraph."
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors='pt')

print(f"Prompt: {prompt}\n")
print("Generating...\n")

start = time.time()
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=150, do_sample=False, temperature=None, top_p=None)
elapsed = time.time() - start

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
n_tokens = outputs.shape[1] - inputs.input_ids.shape[1]

print(response)
print(f"\n--- {n_tokens} tokens in {elapsed:.1f}s = {n_tokens/elapsed:.1f} tok/s ---")
