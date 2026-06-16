import numpy as np
import torch
import torch.nn as nn
from transformers import ViTModel, AutoModel
class GeoCLIP(nn.Module):
    def __init__(self, vision_model_name="google/vit-base-patch16-224", text_model_name="sentence-transformers/all-mpnet-base-v2", embedding_dim=768):
        super().__init__()
        self.vision_encoder = ViTModel.from_pretrained(vision_model_name)
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.v_projection = nn.Linear(self.vision_encoder.config.hidden_size, embedding_dim)
        self.t_projection = nn.Linear(self.text_encoder.config.hidden_size, embedding_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
    def encode_image(self, pixel_values):
        v_outputs = self.vision_encoder(pixel_values=pixel_values)
        v_features = v_outputs.pooler_output
        v_embeddings = self.v_projection(v_features)
        return v_embeddings / v_embeddings.norm(dim=-1, keepdim=True)
        
    def encode_text(self, input_ids, attention_mask):
        t_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = t_outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        t_features = sum_embeddings / sum_mask
        t_embeddings = self.t_projection(t_features)
        return t_embeddings / t_embeddings.norm(dim=-1, keepdim=True)

    def forward(self, pixel_values, input_ids, attention_mask):
        v_embeddings = self.encode_image(pixel_values)
        t_embeddings = self.encode_text(input_ids, attention_mask)
        return v_embeddings, t_embeddings