import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

MODEL_PATH = "../medical_qwen_final_v2"
# MODEL_PATH = "../qwen2.5-7b-instruct"
DATA_PATH = "../med_test_20.json"
OUT_PATH = "outputs/ft_outputs.jsonl"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    fix_mistral_regex=True  
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

data = []
with open(DATA_PATH, encoding="utf-8") as f:
    first = f.read(1)
    f.seek(0)
    if first == "[":  
        data = json.load(f)
    else:           
        for line in f:
            if line.strip():
                data.append(json.loads(line))

print(f"Loaded {len(data)} samples successfully")
# MAX_SAMPLES = 100 # for test
data = data 
with open(OUT_PATH, "w", encoding="utf-8") as fout:
    for item in tqdm(data):

        system_prompt = item["instruction"]
        question = item["input"]
        ground_truth = item.get("output", "")

        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id
            )

        pred = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        ).strip()

        fout.write(json.dumps({
            "question": question,
            "ground_truth": ground_truth,
            "model_output": pred
        }, ensure_ascii=False) + "\n")



print(f" Inference done. Saved to {OUT_PATH}")
