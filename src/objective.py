import torch
import torch.nn.functional as F

def compute_contrastive_loss(v_emb, t_emb, logit_scale):
    device = v_emb.device
    batch_size = v_emb.size(0)
    scale = torch.exp(logit_scale)
    similarity_matrix = torch.matmul(v_emb, t_emb.t()) * scale
    labels = torch.arange(batch_size, device=device)
    loss_images = F.cross_entropy(similarity_matrix, labels)
    loss_texts = F.cross_entropy(similarity_matrix.t(), labels)
    return (loss_images + loss_texts) / 2