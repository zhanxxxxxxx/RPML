from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base_model_path = "./qwen2.5-7b-instruct" # 你的原始模型路径
lora_path = "./qwen_med_results/checkpoint-1200" # 替换为你最后的 checkpoint 文件夹
output_path = "./medical_qwen_final_v2"

print("正在加载原始模型...")
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="cpu", 
    trust_remote_code=True
)

print("正在加载 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, lora_path)

print("正在合并权重...")
model = model.merge_and_unload()

print(f"正在保存最终模型至 {output_path}...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)
print("合并完成！")