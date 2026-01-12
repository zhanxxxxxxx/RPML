import json
from datasets import load_dataset

dataset = load_dataset("/root/zhanx/datasets/keivalya___med_quad-medical_qn_a_dataset/default/0.0.0")

def format_data(example):
    instruction = "You are a professional medical advisor. Please provide a detailed and accurate answer to the health-related question."
    return {
        "instruction": instruction,
        "input": example['Question'],
        "output": example['Answer']
    }

formatted_data = [format_data(ex) for ex in dataset['train']]

with open("med_train.json", "w", encoding="utf-8") as f:
    json.dump(formatted_data, f, ensure_ascii=False, indent=2)

print(f"处理完成！共生成 {len(formatted_data)} 条训练数据。文件已保存为: med_train.json")



from datasets import load_dataset

full_dataset = load_dataset("json", data_files="med_train.json", split="train")


train_testvalid = full_dataset.train_test_split(test_size=0.4, seed=42)

test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)

train_ds = train_testvalid['train']
valid_ds = test_valid['train']
test_ds = test_valid['test']

print(f"数据划分完成：")
print(f"训练集 (Train): {len(train_ds)} 条 (60%)")
print(f"验证集 (Valid): {len(valid_ds)} 条 (20%)")
print(f"测试集 (Test):  {len(test_ds)} 条 (20%)")

train_ds.to_json("med_train_60.json", force_ascii=False)
valid_ds.to_json("med_valid_20.json", force_ascii=False)
test_ds.to_json("med_test_20.json", force_ascii=False)