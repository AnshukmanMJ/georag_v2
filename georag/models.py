import torch
import torch.nn as nn
from transformers import ViTModel
from sentence_transformers import SentenceTransformer

class GeoCLIP(nn.Module):
    def __init__(self, 
                 vision_model_name='google/vit-base-patch16-224', 
                 text_model_name='sentence-transformers/all-mpnet-base-v2', 
                 embedding_dim=768):
        super(GeoCLIP, self).__init__()
        
        # Initialize the Encoders
        print(f"Loading Vision Encoder: {vision_model_name}")
        self.vision_encoder = ViTModel.from_pretrained(vision_model_name)
        
        print(f"Loading Text Encoder: {text_model_name}")
        self.text_encoder = SentenceTransformer(text_model_name)
        
        # Project both to a shared dimension
        self.v_projection = nn.Linear(self.vision_encoder.config.hidden_size, embedding_dim)
        
        text_hidden_size = self.text_encoder.get_sentence_embedding_dimension()
        self.t_projection = nn.Linear(text_hidden_size, embedding_dim)
        
        # Learnable temperature parameter for MNR Loss scaling
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

    def forward_vision(self, pixel_values):
        """Extracts and projects vision features."""
        v_features = self.vision_encoder(pixel_values=pixel_values).pooler_output
        v_emb = self.v_projection(v_features)
        # Normalize
        return v_emb / v_emb.norm(dim=-1, keepdim=True)

    def forward_text(self, text_list):
        """Extracts and projects text features."""
        # Using SentenceTransformer which handles tokenization automatically
        # To make it end-to-end differentiable, we pass raw strings and encode using the underlying modules
        device = next(self.parameters()).device
        features = self.text_encoder.tokenize(text_list)
        features = {k: v.to(device) for k, v in features.items()}
        
        # Pass through the transformer model
        t_features = self.text_encoder(features)["sentence_embedding"]
        t_emb = self.t_projection(t_features)
        # Normalize
        return t_emb / t_emb.norm(dim=-1, keepdim=True)

    def forward(self, pixel_values, text_list):
        v_emb = self.forward_vision(pixel_values)
        t_emb = self.forward_text(text_list)
        return v_emb, t_emb
