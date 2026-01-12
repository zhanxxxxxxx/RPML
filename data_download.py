from datasets import load_dataset

dataset = load_dataset("keivalya/MedQuad-MedicalQnADataset")

print(dataset['train'][0])