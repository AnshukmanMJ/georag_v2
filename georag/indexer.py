import os
import torch
import chromadb
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from transformers import ViTImageProcessor
from georag.models import GeoCLIP

class GeoRAGIndexer:
    def __init__(self, model_path=None, persist_directory="./chroma_db", max_workers=4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_workers = max_workers
        print(f"Initializing Indexer on {self.device}")

        self.model = GeoCLIP().to(self.device)
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded trained model weights from {model_path}")
        else:
            print("Using untrained base model weights (for demonstration)")

        self.model.eval()
        self.processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="georag_index",
            metadata={"hnsw:space": "cosine"},
        )

    # ── Single-item indexing ─────────────────────────────────────────────────

    def index_image(self, image_path, metadata=None):
        if metadata is None:
            metadata = {}
        metadata["type"]   = "image"
        metadata["source"] = image_path

        image        = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)

        with torch.no_grad():
            embedding = self.model.forward_vision(pixel_values).cpu().numpy().tolist()[0]

        self.collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[f"img_{os.path.basename(image_path)}"],
        )
        print(f"Indexed image: {image_path}")

    def index_text(self, text, doc_id, metadata=None):
        if metadata is None:
            metadata = {}
        metadata["type"]   = "text"
        metadata["source"] = doc_id

        with torch.no_grad():
            embedding = self.model.forward_text([text]).cpu().numpy().tolist()[0]

        self.collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            documents=[text],
            ids=[f"txt_{doc_id}"],
        )
        print(f"Indexed text: {doc_id}")

    # ── Batch indexing ───────────────────────────────────────────────────────

    def batch_index_images(self, image_paths, batch_size=8):
        """Index a list of image paths in parallel batches."""
        def _embed_batch(paths):
            images = [Image.open(p).convert("RGB") for p in paths]
            pixel_values = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
            with torch.no_grad():
                return self.model.forward_vision(pixel_values).cpu().numpy().tolist()

        batches = [image_paths[i:i + batch_size] for i in range(0, len(image_paths), batch_size)]
        total_indexed = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_embed_batch, batch): batch for batch in batches}
            for future in as_completed(futures):
                batch    = futures[future]
                embeddings = future.result()
                self.collection.add(
                    embeddings=embeddings,
                    metadatas=[{"type": "image", "source": p} for p in batch],
                    ids=[f"img_{os.path.basename(p)}" for p in batch],
                )
                total_indexed += len(batch)
                print(f"Batch indexed {total_indexed}/{len(image_paths)} images")

        return total_indexed

    def batch_index_texts(self, docs):
        """Index a list of (doc_id, text) tuples in a single batched forward pass."""
        if not docs:
            return 0

        texts   = [text for _, text in docs]
        doc_ids = [doc_id for doc_id, _ in docs]

        with torch.no_grad():
            embeddings = self.model.forward_text(texts).cpu().numpy().tolist()

        self.collection.add(
            embeddings=embeddings,
            metadatas=[{"type": "text", "source": did} for did in doc_ids],
            documents=texts,
            ids=[f"txt_{did}" for did in doc_ids],
        )
        print(f"Batch indexed {len(docs)} text documents")
        return len(docs)

    # ── Search ───────────────────────────────────────────────────────────────

    def search(self, query_text, n_results=3):
        with torch.no_grad():
            query_embedding = self.model.forward_text([query_text]).cpu().numpy().tolist()[0]

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )
