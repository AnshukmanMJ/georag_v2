import os
import chromadb
from concurrent.futures import ThreadPoolExecutor, as_completed
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Lightweight model (~80 MB, fits in Render free tier).
# GeoCLIP is only loaded when actually processing satellite images.
_EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")


class GeoRAGIndexer:
    def __init__(self, model_path=None, persist_directory="./chroma_db", max_workers=4):
        self.max_workers  = max_workers
        self._geo_model   = None   # lazy — only loaded for image indexing
        self._model_path  = model_path

        self._ef = SentenceTransformerEmbeddingFunction(model_name=_EMBED_MODEL)

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="georag_index",
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"Indexer ready (embed model: {_EMBED_MODEL}, persist: {persist_directory})")

    # ── GeoCLIP — lazy load only for image work ──────────────────────────────

    def _get_geo_model(self):
        if self._geo_model is None:
            import torch
            from transformers import ViTImageProcessor
            from georag.models import GeoCLIP

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model  = GeoCLIP().to(device)
            if self._model_path and os.path.exists(self._model_path):
                model.load_state_dict(torch.load(self._model_path, map_location=device))
            model.eval()
            self._geo_model = (model, device, ViTImageProcessor.from_pretrained("google/vit-base-patch16-224"))
        return self._geo_model

    # ── Single-item indexing ─────────────────────────────────────────────────

    def index_image(self, image_path, metadata=None):
        import torch
        from PIL import Image as PILImage

        if metadata is None:
            metadata = {}
        metadata["type"]   = "image"
        metadata["source"] = image_path

        model, device, processor = self._get_geo_model()
        image        = PILImage.open(image_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(device)

        with torch.no_grad():
            embedding = model.forward_vision(pixel_values).cpu().numpy().tolist()[0]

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

        # Let ChromaDB's embedding function handle it — no torch needed
        self.collection.add(
            documents=[text],
            metadatas=[metadata],
            ids=[f"txt_{doc_id}"],
        )
        print(f"Indexed text: {doc_id}")

    # ── Batch indexing ───────────────────────────────────────────────────────

    def batch_index_images(self, image_paths, batch_size=8):
        import torch
        from PIL import Image as PILImage

        model, device, processor = self._get_geo_model()

        def _embed_batch(paths):
            images       = [PILImage.open(p).convert("RGB") for p in paths]
            pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad():
                return model.forward_vision(pixel_values).cpu().numpy().tolist()

        batches       = [image_paths[i:i + batch_size] for i in range(0, len(image_paths), batch_size)]
        total_indexed = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_embed_batch, batch): batch for batch in batches}
            for future in as_completed(futures):
                batch      = futures[future]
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
        if not docs:
            return 0

        texts   = [text    for _, text    in docs]
        doc_ids = [doc_id  for doc_id, _  in docs]

        self.collection.add(
            documents=texts,
            metadatas=[{"type": "text", "source": did} for did in doc_ids],
            ids=[f"txt_{did}" for did in doc_ids],
        )
        print(f"Batch indexed {len(docs)} text documents")
        return len(docs)

    # ── Search ───────────────────────────────────────────────────────────────

    def search(self, query_text, n_results=3):
        return self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
        )
