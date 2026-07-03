import os
import sys
import torch

# Project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)
from trl import SFTTrainer
from peft import LoraConfig

from configs.training_config import *

# ---------------------------
# Tokenizer
# ---------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# ---------------------------
# Model
# ---------------------------
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# ---------------------------
# Dataset
# ---------------------------
dataset_path = os.path.join(BASE_DIR, "dataset", "formatted.json")
dataset = load_dataset("json", data_files=dataset_path)["train"]

# TEMP: use only first 10 rows for quick testing
dataset = dataset.select(range(min(55, len(dataset))))

# ---------------------------
# LoRA Config
# ---------------------------
peft_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

# ---------------------------
# Training Arguments
# ---------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    learning_rate=LEARNING_RATE,
    logging_steps=1,
    num_train_epochs=EPOCHS,
    save_strategy="epoch",
    fp16=False,
    bf16=False,
    optim="adamw_torch",
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    report_to="none",
    dataloader_pin_memory=False,
)

# ---------------------------
# Trainer
# ---------------------------
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

# ---------------------------
# Debug prints
# ---------------------------
print("Dataset path:", dataset_path)
print("Dataset size used for training:", len(dataset))
print("First sample:", dataset[0])

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

print("EPOCHS =", EPOCHS)
print("BATCH_SIZE =", BATCH_SIZE)
print("GRADIENT_ACCUMULATION =", GRADIENT_ACCUMULATION)

# ---------------------------
# Train
# ---------------------------
trainer.train()

# ---------------------------
# Save model
# ---------------------------
trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
print("Training completed successfully!")