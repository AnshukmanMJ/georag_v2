import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

# BM25 mode is the default. Set GEORAG_FULL=true locally to use
# ChromaDB + ONNX embeddings for semantic search with satellite images.
LITE_MODE = os.environ.get("GEORAG_FULL", "false").lower() != "true"


class GeoRAGIndexer:
    def __init__(self, model_path=None, persist_directory="./chroma_db", max_workers=4):
        self.max_workers = max_workers
        self._geo_model  = None
        self._model_path = model_path

        if LITE_MODE:
            self._mode = "bm25"
            self._init_bm25(persist_directory)
        else:
            self._mode = "chroma"
            self._init_chroma(persist_directory)

    # ── Backend init ──────────────────────────────────────────────────────────

    def _init_chroma(self, persist_directory):
        import chromadb
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name="georag_index",
            embedding_function=DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        print(f"ChromaDB indexer ready (persist: {persist_directory})")

    def _init_bm25(self, persist_directory):
        os.makedirs(persist_directory, exist_ok=True)
        self._bm25_path = os.path.join(persist_directory, "bm25_docs.json")
        self._bm25_docs: list[dict] = []
        self._bm25_obj  = None
        if os.path.exists(self._bm25_path):
            with open(self._bm25_path) as f:
                self._bm25_docs = json.load(f)
            self._rebuild_bm25()
        print(f"BM25 indexer ready ({len(self._bm25_docs)} docs, persist: {self._bm25_path})")

    def _rebuild_bm25(self):
        if self._bm25_docs:
            from rank_bm25 import BM25Okapi
            self._bm25_obj = BM25Okapi([d["text"].lower().split() for d in self._bm25_docs])

    def _save_bm25(self):
        with open(self._bm25_path, "w") as f:
            json.dump(self._bm25_docs, f)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def count(self) -> int:
        if self._mode == "chroma":
            return self._collection.count()
        return len(self._bm25_docs)

    def get_all_metadata(self) -> list:
        if self._mode == "chroma":
            return self._collection.get(include=["metadatas"]).get("metadatas") or []
        return [{"type": d["type"], "source": d["source"]} for d in self._bm25_docs]

    # ── Text indexing ─────────────────────────────────────────────────────────

    def index_text(self, text, doc_id, metadata=None):
        meta = {**(metadata or {}), "type": "text", "source": doc_id}
        if self._mode == "chroma":
            self._collection.add(documents=[text], metadatas=[meta], ids=[f"txt_{doc_id}"])
        else:
            if any(d["id"] == f"txt_{doc_id}" for d in self._bm25_docs):
                return
            self._bm25_docs.append({"id": f"txt_{doc_id}", "text": text, "type": "text", "source": doc_id})
            self._save_bm25()
            self._rebuild_bm25()
        print(f"Indexed text: {doc_id}")

    def batch_index_texts(self, docs):
        if not docs:
            return 0
        texts, doc_ids = zip(*docs)

        if self._mode == "chroma":
            self._collection.add(
                documents=list(texts),
                metadatas=[{"type": "text", "source": did} for did in doc_ids],
                ids=[f"txt_{did}" for did in doc_ids],
            )
        else:
            existing = {d["id"] for d in self._bm25_docs}
            added    = 0
            for doc_id, text in docs:
                if f"txt_{doc_id}" not in existing:
                    self._bm25_docs.append({"id": f"txt_{doc_id}", "text": text, "type": "text", "source": doc_id})
                    added += 1
            if added:
                self._save_bm25()
                self._rebuild_bm25()

        print(f"Batch indexed {len(docs)} text documents")
        return len(docs)

    # ── Image indexing (GeoCLIP — always lazy) ────────────────────────────────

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

    def index_image(self, image_path, metadata=None):
        import torch
        from PIL import Image as PILImage
        meta = {**(metadata or {}), "type": "image", "source": image_path}
        model, device, processor = self._get_geo_model()
        image        = PILImage.open(image_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            embedding = model.forward_vision(pixel_values).cpu().numpy().tolist()[0]
        if self._mode == "chroma":
            self._collection.add(embeddings=[embedding], metadatas=[meta], ids=[f"img_{os.path.basename(image_path)}"])
        else:
            self._bm25_docs.append({"id": f"img_{os.path.basename(image_path)}", "text": image_path, "type": "image", "source": image_path})
            self._save_bm25()
            self._rebuild_bm25()
        print(f"Indexed image: {image_path}")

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
                if self._mode == "chroma":
                    self._collection.add(
                        embeddings=embeddings,
                        metadatas=[{"type": "image", "source": p} for p in batch],
                        ids=[f"img_{os.path.basename(p)}" for p in batch],
                    )
                total_indexed += len(batch)
                print(f"Batch indexed {total_indexed}/{len(image_paths)} images")
        return total_indexed

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query_text, n_results=3):
        if self._mode == "chroma":
            return self._collection.query(query_texts=[query_text], n_results=n_results)

        if not self._bm25_obj or not self._bm25_docs:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        import numpy as np
        scores    = self._bm25_obj.get_scores(query_text.lower().split())
        top_n     = min(n_results, len(self._bm25_docs))
        top_idx   = np.argsort(scores)[::-1][:top_n]
        max_score = max(scores) if max(scores) > 0 else 1.0

        ids, documents, metadatas, distances = [], [], [], []
        for i in top_idx:
            d = self._bm25_docs[i]
            ids.append(d["id"])
            documents.append(d["text"])
            metadatas.append({"type": d["type"], "source": d["source"]})
            distances.append(round(float(1.0 - scores[i] / max_score), 4))

        return {"ids": [ids], "documents": [documents], "metadatas": [metadatas], "distances": [distances]}
