
import torch
from transformers import TrainingArguments, Trainer
from config import *
from data import load_data
from model import load_model

model, tokenizer = load_model(MODEL_NAME)
dataset = load_data(DATASET_NAME)

def tokenize(example):
    text = f"Instruction: {example['instruction']}\nResponse: {example['output']}"
    return tokenizer(text, truncation=True, padding="max_length", max_length=MAX_SEQ_LENGTH)

tokenized_dataset = dataset.map(tokenize, remove_columns=dataset.column_names)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    fp16=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

trainer.train()
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
