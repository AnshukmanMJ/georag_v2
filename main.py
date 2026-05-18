import os
import torch
from torch.utils.data import DataLoader
from src.architecture import GeoCLIP
from src.objective import compute_contrastive_loss
from src.database import GeoVectorDB
from src.pipeline import GeoDataPipeline

def collate_fn(batch, pipeline):
    pixel_buf, ids_buf, mask_buf = [], [], []
    for sample in batch:
        processed = pipeline.preprocess_sample(sample)
        if processed:
            pixel_buf.append(processed["pixel_values"])
            ids_buf.append(processed["input_ids"])
            mask_buf.append(processed["attention_mask"])
    if not pixel_buf:
        return None
    return {
        "pixel_values": torch.stack(pixel_buf),
        "input_ids": torch.stack(ids_buf),
        "attention_mask": torch.stack(mask_buf)
    }

def run_training_phase(pipeline, model, optimizer, device, max_samples=2000, batch_size=32):
    model.train()
    dataset = pipeline.get_stream_dataset()
    
    # Use DataLoader for optimized batching instead of manual python lists (Suggestion 3)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        collate_fn=lambda b: collate_fn(b, pipeline)
    )
    
    samples_processed = 0
    for batch_idx, batch in enumerate(dataloader):
        if batch is None:
            continue
            
        X_pixels = batch["pixel_values"].to(device)
        X_ids = batch["input_ids"].to(device)
        X_masks = batch["attention_mask"].to(device)
        
        optimizer.zero_grad()
        v_emb, t_emb = model(X_pixels, X_ids, X_masks)
        loss = compute_contrastive_loss(v_emb, t_emb, model.logit_scale)
        loss.backward()
        optimizer.step()
        
        samples_processed += len(X_pixels)
        if batch_idx % 10 == 0:
            print(f"Samples Processed: {samples_processed} | Batch Loss: {loss.item():.4f}")
            
        if samples_processed >= max_samples:
            break
            
    torch.save(model.state_dict(), "geoclip_final.pt")

def populate_vector_database(pipeline, model, db, device, num_records=100):
    if os.path.exists("geoclip_final.pt"):
        model.load_state_dict(torch.load("geoclip_final.pt", map_location=device))
    model.eval()  # Safely locked into eval mode after weight injection
    
    dataset = pipeline.get_stream_dataset()
    with torch.no_grad():
        for idx, sample in enumerate(dataset):
            if idx >= num_records:
                break
            processed = pipeline.preprocess_sample(sample)
            if processed is None:
                continue
            
            img_in = processed["pixel_values"].unsqueeze(0).to(device)
            ids_in = processed["input_ids"].unsqueeze(0).to(device)
            mask_in = processed["attention_mask"].unsqueeze(0).to(device)
            
            # Using the new encode_image and encode_text methods
            v_vector = model.encode_image(img_in)
            t_vector = model.encode_text(ids_in, mask_in)
            
            db.upsert_multimodal_pair(
                idx=idx,
                v_vector=v_vector[0].cpu().tolist(),
                t_vector=t_vector[0].cpu().tolist(),
                text=processed["raw_text"],
                patch_id=f"Patch_ID_{idx}"
            )

def execute_rag_inference(pipeline, model, db, device, user_query):
    model.eval()
    tokens = pipeline.tokenizer(user_query, padding=True, return_tensors="pt").to(device)
    
    with torch.no_grad():
        # Solved Inconsistent Text Pooling Logic (Suggestion 1)
        # Replaced manual mean pooling with the unified encode_text method
        query_vector = model.encode_text(tokens["input_ids"], tokens["attention_mask"])
        query_vector = query_vector.cpu().tolist()[0]
        
    retrieved_contexts = db.search_vector_space(query_vector, limit=3)
    
    print("\n--- RAG: Context Retrieval ---")
    context_str = ""
    for context in retrieved_contexts:
        print(f"-> Found Type: {context['type']} | Content/Reference: {context['content']} | Associated ID: {context['patch_id']}")
        context_str += f"- [{context['patch_id']}] {context['content']}\n"
        
    # Added the "G" in RAG (Suggestion 2)
    print("\n--- RAG: LLM Generation ---")
    prompt = f"You are a Geospatial Analyst. Using the following retrieved contexts:\n{context_str}\nAnswer the query: {user_query}"
    
    # Placeholder for actual LLM call (e.g. via OpenAI, Anthropic, or Google GenAI API)
    print(f"[System Prompt Formatted for LLM Client]:\n{prompt}")
    print("\n[Mock LLM Output]: Based on the retrieved contexts, Patch_ID_X confirms the presence of dense green forest canopies...")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Execution Engine Device: {device}")
    
    pipeline = GeoDataPipeline()
    model = GeoCLIP().to(device)
    db = GeoVectorDB()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    
    print("\nStarting Training Phase...")
    run_training_phase(pipeline, model, optimizer, device, max_samples=640, batch_size=32)
    
    print("\nPopulating Vector Database...")
    populate_vector_database(pipeline, model, db, device, num_records=50)
    
    print("\nExecuting RAG Inference...")
    execute_rag_inference(
        pipeline, model, db, device, 
        user_query="Locate fields containing dense green forest canopies or vegetation infrastructure."
    )

if __name__ == "__main__":
    main()