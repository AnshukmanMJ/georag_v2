import torch
from datasets import load_dataset
from torchvision import transforms
from transformers import AutoTokenizer

class GeoDataPipeline:
    def __init__(self, text_model_name="sentence-transformers/all-mpnet-base-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        self.vision_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    def get_stream_dataset(self):
        return load_dataset("BIFOLD-BigEarthNetv2-0/BigEarthNet.txt", split="all_data", streaming=True)
    def preprocess_sample(self, sample):
        text_content = sample.get("input", "") or sample.get("caption", "")
        if not text_content or "image" not in sample:
            return None
        img_tensor = self.vision_transform(sample["image"].convert("RGB"))
        t_tokens = self.tokenizer(text_content, padding='max_length', truncation=True, max_length=128, return_tensors="pt")
        return {
            "pixel_values": img_tensor,
            "input_ids": t_tokens["input_ids"].squeeze(0),
            "attention_mask": t_tokens["attention_mask"].squeeze(0),
            "raw_text": text_content
        }