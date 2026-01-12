import json
import matplotlib.pyplot as plt
import os

file_path = "/root/zhanx/qwen_med_results/checkpoint-1848/trainer_state.json"

if not os.path.exists(file_path):
    print(f"未找到文件 {file_path}")
else:
    with open(file_path, 'r') as f:
        data = json.load(f)

    history = data['log_history']

    train_steps = [e['step'] for e in history if 'loss' in e]
    train_loss = [e['loss'] for e in history if 'loss' in e]
    train_acc = [e['mean_token_accuracy'] for e in history if 'mean_token_accuracy' in e]
    
    eval_steps = [e['step'] for e in history if 'eval_loss' in e]
    eval_loss = [e['eval_loss'] for e in history if 'eval_loss' in e]
    eval_acc = [e['eval_mean_token_accuracy'] for e in history if 'eval_mean_token_accuracy' in e]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.plot(train_steps, train_loss, label='Training Loss', color='#1f77b4', alpha=0.6)
    ax1.plot(eval_steps, eval_loss, label='Validation Loss', color='#d62728', marker='o', markersize=4)
    ax1.set_title('Loss Convergence (SFT)', fontsize=14)
    ax1.set_xlabel('Steps')
    ax1.set_ylabel('Loss Value')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2.plot(train_steps, train_acc, label='Training Accuracy', color='#2ca02c', alpha=0.6)
    ax2.plot(eval_steps, eval_acc, label='Validation Accuracy', color='#9467bd', marker='s', markersize=4)
    ax2.set_title('Token Accuracy (Clinical Knowledge)', fontsize=14)
    ax2.set_xlabel('Steps')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('medical_qwen_report_plots.png', dpi=300)
    plt.show()
    print("完成，图片已保存为 medical_qwen_report_plots.png")