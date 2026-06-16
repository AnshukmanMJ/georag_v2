import os
import torch
import chromadb
from chromadb.config import Settings
from PIL import Image
from transformers import ViTImageProcessor
from georag.models import GeoCLIP

class GeoRAGIndexer:
    def __init__(self, model_path=None, persist_directory="./chroma_db"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing Indexer on {self.device}")
        
        # Load Model
        self.model = GeoCLIP().to(self.device)
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded trained model weights from {model_path}")
        else:
            print("Using untrained base model weights (for demonstration)")
        
        self.model.eval()
        self.processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # We use a single collection for multi-modal search
        self.collection = self.client.get_or_create_collection(
            name="georag_index",
            metadata={"hnsw:space": "cosine"}
        )

    def index_image(self, image_path, metadata=None):
        if metadata is None:
            metadata = {}
        metadata['type'] = 'image'
        metadata['source'] = image_path
        
        image = Image.open(image_path).convert('RGB')
        pixel_values = self.processor(images=image, return_tensors="pt")['pixel_values'].to(self.device)
        
        with torch.no_grad():
            embedding = self.model.forward_vision(pixel_values).cpu().numpy().tolist()[0]
            
        self.collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[f"img_{os.path.basename(image_path)}"]
        )
        print(f"Indexed Image: {image_path}")

    def index_text(self, text, doc_id, metadata=None):
        if metadata is None:
            metadata = {}
        metadata['type'] = 'text'
        metadata['source'] = doc_id
        
        with torch.no_grad():
            embedding = self.model.forward_text([text]).cpu().numpy().tolist()[0]
            
        self.collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            documents=[text],
            ids=[f"txt_{doc_id}"]
        )
        print(f"Indexed Text: {doc_id}")
        
    def search(self, query_text, n_results=3):
        with torch.no_grad():
            query_embedding = self.model.forward_text([query_text]).cpu().numpy().tolist()[0]
            
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

if __name__ == "__main__":
    # Example usage
    indexer = GeoRAGIndexer()
    indexer.index_text("This report documents historical glacier calving in the northern region.", "doc1")
    indexer.index_text("Urban development has caused severe terrain deformation in sector 4.", "doc2")
    
    # Generate a dummy image to test indexing
    img_path = "dummy.jpg"
    img = Image.new('RGB', (224, 224), color = (73, 109, 137))
    img.save(img_path)
    indexer.index_image(img_path)
    
    print("\nSearching for 'glacier':")
    results = indexer.search("glacier")
    print(results)
    
    if os.path.exists(img_path):
        os.remove(img_path)
