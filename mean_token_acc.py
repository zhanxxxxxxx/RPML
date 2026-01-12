import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import json
import gc

ORIGINAL_MODEL = "./qwen2.5-7b-instruct"
FINETUNED_MODEL = "./medical_qwen_final_v2"
TEST_DATA_PATH = "med_test_20.json"
MAX_SAMPLES = 400
MAX_LENGTH = 512


def load_model_and_tokenizer(path):
    print(f"\n[INFO] Loading model from: {path}")
    tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    return model, tokenizer


def run_token_accuracy_evaluation(model, tokenizer, data):
    """
    复现 TRL / SFTTrainer 的 eval_mean_token_accuracy
    """
    correct_tokens = 0
    total_tokens = 0

    prompt_template = (
        "<|im_start|>system\n"
        "You are a professional medical advisor. Please provide a detailed and accurate answer to the health-related question."
        "<|im_end|>\n"
        "<|im_start|>user\n{}\n<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    print(f"\n[INFO] Running token-level accuracy on {len(data)} samples...")

    with torch.no_grad():
        for idx, item in enumerate(tqdm(data)):
            instruction = (
                item.get("instruction")
                or item.get("question")
                or item.get("input")
            )
            target = item.get("output") or item.get("answer")

            if not instruction or not target:
                continue

            prompt = prompt_template.format(instruction)
            full_text = prompt + target

            # tokenize full sequence
            enc = tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH
            ).to(model.device)

            input_ids = enc.input_ids
            attention_mask = enc.attention_mask

            labels = input_ids.clone()

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]
            prompt_len = len(prompt_ids)

            labels[:, :prompt_len] = -100  # ignore prompt

            # forward
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            logits = outputs.logits

            # shift for causal LM
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            mask = shift_labels != -100
            preds = shift_logits.argmax(dim=-1)

            correct = (preds == shift_labels) & mask

            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()

            if idx < 2 and mask.sum().item() > 0:
                acc = correct.sum().item() / mask.sum().item()
                print(f"\n--- Case {idx+1} ---")
                print(f"Token Accuracy: {acc:.4f}")

    if total_tokens == 0:
        return 0.0

    return 100.0 * correct_tokens / total_tokens


print("[INFO] Loading test data...")
test_data = []
with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
    content = f.read().strip()
    if content.startswith("["):
        test_data = json.loads(content)
    else:
        f.seek(0)
        test_data = [json.loads(line) for line in f if line.strip()]

# test_data = test_data[:MAX_SAMPLES]
print(f"[INFO] Loaded {len(test_data)} samples.")


model_o, tok_o = load_model_and_tokenizer(ORIGINAL_MODEL)
score_orig = run_token_accuracy_evaluation(model_o, tok_o, test_data)

del model_o, tok_o
gc.collect()
torch.cuda.empty_cache()


model_f, tok_f = load_model_and_tokenizer(FINETUNED_MODEL)
score_ft = run_token_accuracy_evaluation(model_f, tok_f, test_data)

del model_f, tok_f
gc.collect()
torch.cuda.empty_cache()


print("\n" + "=" * 60)
print(f"{'Model':<30} | {'Mean Token Accuracy':>20}")
print("-" * 60)
print(f"{'Base Qwen2.5-7B':<30} | {score_orig:>19.2f}%")
print(f"{'Medical-Qwen (Finetuned)':<30} | {score_ft:>19.2f}%")
print("-" * 60)
print(f"{'Δ Improvement':<30} | {score_ft - score_orig:>+19.2f}%")
print("=" * 60)
