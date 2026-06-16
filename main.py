import argparse
import os
from georag.data import setup_dataset
from georag.train import train_model
from georag.indexer import GeoRAGIndexer
from georag.agent import GeoRAGAgent

def setup_data():
    print("=== Step 1: Downloading & Preparing BigEarthNet Dataset ===")
    setup_dataset()
    print("Dataset prepared.")

def run_training():
    print("=== Step 2: Training Cross-Modal Alignment ===")
    if not os.path.exists("data/bigearthnet/metadata.csv"):
        print("Metadata not found — running setup first...")
        setup_data()
    train_model(metadata_path="data/bigearthnet/metadata.csv", epochs=2)

def build_index(max_images=50, batch_size=8, workers=4):
    print("=== Step 3: Building Multi-Modal Index ===")
    indexer = GeoRAGIndexer(
        model_path="models/georag_model.pth",
        max_workers=workers,
    )

    images_dir = "data/bigearthnet/images"
    if os.path.exists(images_dir):
        image_paths = [
            os.path.join(images_dir, f)
            for f in os.listdir(images_dir)
            if f.endswith(".jpg")
        ][:max_images]

        if image_paths:
            print(f"Batch-indexing {len(image_paths)} images (batch_size={batch_size}, workers={workers})...")
            indexer.batch_index_images(image_paths, batch_size=batch_size)

    docs = [
        ("doc_101", "A comprehensive geological survey of region alpha showing historical glacier calving and ice loss over the last decade."),
        ("doc_102", "Satellite radar telemetry indicates severe terrain deformation along the western fault line following recent seismic events."),
        ("doc_103", "Hydrological models predict localized water volume spikes in the lower basin due to unprecedented rainfall patterns."),
    ]
    indexer.batch_index_texts(docs)
    print("Indexing complete.")

def query_agent(question):
    print("=== Step 4: Querying GeoRAG Agent ===")
    if "NVIDIA_API_KEY" not in os.environ:
        print("Error: NVIDIA_API_KEY environment variable is required.")
        return
    agent    = GeoRAGAgent(model_path="models/georag_model.pth")
    response = agent.run(question)
    print("\n=== Agent Response ===")
    print(response)

def serve(host="0.0.0.0", port=8000):
    import uvicorn
    print(f"=== Starting GeoRAG API server on {host}:{port} ===")
    uvicorn.run("api:app", host=host, port=port, reload=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GeoRAG: Multi-Modal Earth Observation RAG")
    parser.add_argument("--setup",       action="store_true",  help="Download and prepare BigEarthNet dataset")
    parser.add_argument("--train",       action="store_true",  help="Train the cross-modal GeoCLIP model")
    parser.add_argument("--index",       action="store_true",  help="Build the vector index")
    parser.add_argument("--query",       type=str,             help="Query the agent with a hypothesis")
    parser.add_argument("--serve",       action="store_true",  help="Start the FastAPI server")
    parser.add_argument("--host",        type=str, default="0.0.0.0")
    parser.add_argument("--port",        type=int, default=8000)
    parser.add_argument("--max-images",  type=int, default=50)
    parser.add_argument("--batch-size",  type=int, default=8)
    parser.add_argument("--workers",     type=int, default=4)

    args = parser.parse_args()

    if args.setup:
        setup_data()
    elif args.train:
        run_training()
    elif args.index:
        build_index(args.max_images, args.batch_size, args.workers)
    elif args.query:
        query_agent(args.query)
    elif args.serve:
        serve(args.host, args.port)
    else:
        parser.print_help()
