import torch
import os
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

model_name_or_path = "./qwen2.5-7b-instruct"
train_file = "med_train_60.json"
valid_file = "med_valid_20.json"
test_file = "med_test_20.json" 
output_dir = "./qwen_med_results"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

def formatting_prompts_func(example):
    text = (
        f"<|im_start|>system\n{example['instruction']}<|im_end|>\n"
        f"<|im_start|>user\n{example['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n{example['output']}<|im_end|>"
    )
    return text

sft_config = SFTConfig(
    output_dir=output_dir,
    max_length=512,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    lr_scheduler_type="cosine",
    logging_steps=10,
    bf16=True,
    report_to="none",
    dataset_text_field="text",
    eval_strategy="steps",           
    eval_steps=50,                   
    save_strategy="steps",           
    save_steps=200,
    load_best_model_at_end=True,     
    metric_for_best_model="eval_loss",
    save_total_limit=3,              
)
sft_config = SFTConfig(
    output_dir="./qwen_med_results",
    max_length=512,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    lr_scheduler_type="cosine",
    logging_steps=10,            
    eval_strategy="steps", 
    eval_steps=50,               
    save_strategy="steps",
    save_steps=50,
    load_best_model_at_end=True,
    bf16=True,
    report_to="none",            
    dataset_text_field="text",
)

train_dataset = load_dataset("json", data_files="med_train_60.json", split="train")
valid_dataset = load_dataset("json", data_files="med_valid_20.json", split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    peft_config=peft_config,
    args=sft_config,
    formatting_func=formatting_prompts_func,
    processing_class=tokenizer,
)

if __name__ == "__main__":
    train_result = trainer.train()
    
    trainer.save_model("./qwen_med_results/best_lora_weights")
    
    history = trainer.state.log_history
    
    train_loss = []
    eval_loss = []
    train_steps = []
    eval_steps = []

    for entry in history:
        if 'loss' in entry and 'step' in entry:
            train_loss.append(entry['loss'])
            train_steps.append(entry['step'])
        if 'eval_loss' in entry and 'step' in entry:
            eval_loss.append(entry['eval_loss'])
            eval_steps.append(entry['step'])

 