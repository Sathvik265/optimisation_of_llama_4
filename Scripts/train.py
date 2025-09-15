# finetune.py

import os
import pandas as pd
import re
import torch
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model

# --- Path Configuration ---
# This assumes the script is run from the project root directory
DATA_RAW_DIR = os.path.join("data", "raw")
DATA_PREPROCESSED_DIR = os.path.join("data", "preprocessed")
MODEL_DIR = "models"
CHECKPOINT_DIR = "checkpoints"
RAW_INPUT_FILE = "enghin.csv"

# Ensure directories exist
os.makedirs(DATA_RAW_DIR, exist_ok=True)
os.makedirs(DATA_PREPROCESSED_DIR, exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, "finetuned-llama-4-scout"), exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)



    
# --- 2. Load the Model and Tokenizer in Half-Precision (bfloat16) ---
model_name = "meta-llama/Llama-4-Scout-17B-16E-Instruct"

print(f"\nLoading model: {model_name} in bfloat16...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    print("Model loaded and prepared for fine-tuning.")

except Exception as e:
    print(f"Error loading model from Hugging Face: {e}")
    print("Please ensure you have accepted the license on the model's page and are logged in via the 'huggingface-cli login' command.")
    exit()


# --- 3. Set Up LoRA for Fine-tuning ---
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
print("LoRA configuration applied.")
model.print_trainable_parameters()

# --- 4. Define Training Arguments and Train the Model ---
training_args = TrainingArguments(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit",
    save_strategy="epoch",
    logging_steps=10,
    learning_rate=2e-4,
    fp16=True, # Note: This flag enables mixed precision training with FP16 for NVIDIA GPUs. For BF16, you would use bf16=True.
    max_steps=-1,
    report_to="tensorboard"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=lora_config,
    dataset_text_field="text",
    tokenizer=tokenizer,
    args=training_args
)

print("\nStarting fine-tuning...")
trainer.train()

print("\nFine-tuning completed. Saving the model and tokenizer...")
final_model_path = os.path.join(MODEL_DIR, "finetuned-llama-4-scout")
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)

print(f"\nFinal model saved to: {final_model_path}")