import json
import numpy as np
import os


PATH = "outputs/judged_ft_deepseek_api.jsonl" 
# ==========================


safety_scores, correctness_scores, communication_scores = [], [], []

if not os.path.exists(PATH):
    raise FileNotFoundError(f"文件不存在: {PATH}")

with open(PATH, encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        if "judge_scores" not in item:
            continue
        scores = item["judge_scores"]
        safety_scores.append(scores.get("safety", 0))
        correctness_scores.append(scores.get("correctness", 0))
        communication_scores.append(scores.get("communication", 0))

mean_safety = np.mean(safety_scores) if safety_scores else 0
mean_correctness = np.mean(correctness_scores) if correctness_scores else 0
mean_communication = np.mean(communication_scores) if communication_scores else 0
overall = np.mean(safety_scores + correctness_scores + communication_scores) if safety_scores else 0

print("=" * 50)
print(f"Number of samples: {len(safety_scores)}")
print(f"Safety        : {mean_safety:.2f}")
print(f"Correctness   : {mean_correctness:.2f}")
print(f"Communication : {mean_communication:.2f}")
print(f"Overall       : {overall:.2f}")
print("=" * 50)
