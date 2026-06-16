import argparse
import os
from georag.data import setup_dataset
from georag.train import train_model
from georag.indexer import GeoRAGIndexer
from georag.agent import GeoRAGAgent

def setup_data():
    print("=== Step 1: Downloading & Preparing BigEarthNet Dataset ===")
    df = setup_dataset()
    print("Dataset prepared. Ready for training.")

def run_training():
    print("=== Step 2: Training Cross-Modal Alignment ===")
    if not os.path.exists("data/bigearthnet/metadata.csv"):
        print("Dataset metadata not found. Running setup first...")
        setup_data()
    train_model(metadata_path="data/bigearthnet/metadata.csv", epochs=2)

def build_index():
    print("=== Step 3: Building Multi-Modal Index ===")
    indexer = GeoRAGIndexer(model_path="models/georag_model.pth")
    
    # Index real images
    if os.path.exists("data/bigearthnet/images"):
        # Just index first 50 to save time
        count = 0
        for img_file in os.listdir("data/bigearthnet/images"):
            if img_file.endswith(".jpg") and count < 50:
                indexer.index_image(os.path.join("data/bigearthnet/images", img_file))
                count += 1
                
    # Index some mock technical documents
    docs = [
        ("doc_101", "A comprehensive geological survey of region alpha showing historical glacier calving and ice loss over the last decade."),
        ("doc_102", "Satellite radar telemetry indicates severe terrain deformation along the western fault line following recent seismic events."),
        ("doc_103", "Hydrological models predict localized water volume spikes in the lower basin due to unprecedented rainfall patterns.")
    ]
    for doc_id, text in docs:
        indexer.index_text(text, doc_id)
        
    print("Indexing complete.")

def query_agent(question):
    print(f"=== Step 4: Querying GeoRAG Agent ===")
    if "GOOGLE_API_KEY" not in os.environ:
        print("Error: GOOGLE_API_KEY environment variable is required to run the agent.")
        return
        
    agent = GeoRAGAgent(model_path="models/georag_model.pth")
    response = agent.run(question)
    print("\n=== Agent Response ===")
    print(response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GeoRAG: Multi-Modal Earth Observation RAG")
    parser.add_argument('--setup', action='store_true', help='Generate mock dataset')
    parser.add_argument('--train', action='store_true', help='Train the cross-modal model')
    parser.add_argument('--index', action='store_true', help='Build the vector index')
    parser.add_argument('--query', type=str, help='Query the agent with a hypothesis')
    
    args = parser.parse_args()
    
    if args.setup:
        setup_data()
    elif args.train:
        run_training()
    elif args.index:
        build_index()
    elif args.query:
        query_agent(args.query)
    else:
        parser.print_help()
