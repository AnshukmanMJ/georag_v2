import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from transformers import ViTImageProcessor
from georag.models import GeoCLIP

class GeoRAGDataset(Dataset):
    def __init__(self, metadata_path, image_processor_name='google/vit-base-patch16-224'):
        self.data = pd.read_csv(metadata_path)
        self.processor = ViTImageProcessor.from_pretrained(image_processor_name)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = row['image_path']
        caption = row['caption']
        
        image = Image.open(image_path).convert('RGB')
        pixel_values = self.processor(images=image, return_tensors="pt")['pixel_values'].squeeze(0)
        
        return pixel_values, caption

def mnr_loss(image_embeddings, text_embeddings, logit_scale):
    """
    Multiple Negatives Ranking Loss (InfoNCE)
    """
    # Scale logits by temperature parameter
    logits = torch.matmul(image_embeddings, text_embeddings.T) * logit_scale.exp()
    labels = torch.arange(logits.shape[0]).to(logits.device)
    
    loss_i2t = nn.CrossEntropyLoss()(logits, labels)
    loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)
    
    return (loss_i2t + loss_t2i) / 2.0

def train_model(metadata_path="mock_data/metadata.csv", epochs=3, batch_size=4, learning_rate=1e-5):
    print("Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GeoCLIP().to(device)
    
    print("Loading dataset...")
    dataset = GeoRAGDataset(metadata_path)
    # custom collate_fn because text is a list of strings
    def collate_fn(batch):
        pixel_values = torch.stack([item[0] for item in batch])
        captions = [item[1] for item in batch]
        return pixel_values, captions
        
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    print(f"Starting training on {device}...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for step, (pixel_values, captions) in enumerate(dataloader):
            pixel_values = pixel_values.to(device)
            
            optimizer.zero_grad()
            
            image_embeds = model.forward_vision(pixel_values)
            text_embeds = model.forward_text(captions)
            
            loss = mnr_loss(image_embeds, text_embeds, model.logit_scale)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs} | Step {step+1}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
        print(f"Epoch {epoch+1} average loss: {total_loss/len(dataloader):.4f}")
        
    # Save the aligned model weights
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/georag_model.pth")
    print("Model saved to models/georag_model.pth")

if __name__ == "__main__":
    train_model()
