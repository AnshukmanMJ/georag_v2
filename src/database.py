from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

class GeoVectorDB:
    def __init__(self, collection_name="geospatial_knowledge", embedding_dim=768):
        self.client = QdrantClient(":memory:")
        self.collection_name = collection_name  
        if not self.client.collection_exists(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
            )

    def upsert_multimodal_pair(self, idx, v_vector, t_vector, text, patch_id):
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=idx * 2, 
                    vector=t_vector, 
                    payload={"type": "text", "content": text, "patch_id": patch_id}
                ),
                PointStruct(
                    id=idx * 2 + 1, 
                    vector=v_vector, 
                    payload={"type": "image", "content": f"Vision Anchor for {patch_id}", "patch_id": patch_id}
                )
            ]
        )

    def search_vector_space(self, query_vector, limit=3):
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit
        )
        return response.points