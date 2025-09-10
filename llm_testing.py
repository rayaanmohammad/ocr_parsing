from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel
import torch

# Load GPT-2 model and tokenizer
model_name = 'gpt2'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# Move the model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Print whether the model is using the GPU or CPU
if torch.cuda.is_available():
    print("The model is using GPU for processing.")
else:
    print("The model is using CPU for processing.")

# Print the maximum token limit
max_token_limit = model.config.n_positions
print(f"Maximum token limit: {max_token_limit}")

# Use GPT-2 for text generation
input_text = "Describe an elephant."
inputs = tokenizer(input_text, return_tensors="pt").to(device)

# Generate a description
outputs = model.generate(inputs['input_ids'], max_length=500, num_return_sequences=1)

# Decode and print the result
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"GPT-2 description of an elephant: {generated_text}")
