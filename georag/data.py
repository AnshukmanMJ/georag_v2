import os

try:
    import pandas as pd
    from datasets import load_dataset
    from PIL import Image
except ImportError:
    raise SystemExit(
        "ML dependencies missing. Run: pip install -r requirements-dev.txt"
    )

def download_and_prepare_bigearthnet(base_dir="data/bigearthnet", num_samples=500):
    """
    Downloads the BigEarthNet-txt dataset and prepares it for training.
    """
    os.makedirs(base_dir, exist_ok=True)
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    print("Loading BigEarthNet-txt dataset...")
    
    try:
        # Load the dataset directly into your pipeline as requested
        dataset = load_dataset("BigEarthNet/BigEarthNet-txt", split="train", streaming=True)
    except Exception as e:
        print(f"Failed to load 'BigEarthNet/BigEarthNet-txt': {e}")
        print("Attempting to use standard HuggingFace path: 'BIFOLD-BigEarthNetv2-0/BigEarthNet.txt'")
        # Fallback to the official HuggingFace path if the alias isn't local
        dataset = load_dataset("BIFOLD-BigEarthNetv2-0/BigEarthNet.txt", split="all_data", streaming=True)
    
    data = []
    
    print(f"Preparing {num_samples} image-text pairs...")
    
    # Process the dataset
    iterator = iter(dataset)
    for i in range(num_samples):
        try:
            item = next(iterator)
        except StopIteration:
            break
            
        # Extract image
        # BigEarthNet might have multiple bands or standard 'image' key depending on the version
        if "image" in item:
            img = item["image"]
        elif "rgb" in item:
            img = item["rgb"]
        else:
            # Fallback if structure is unexpected
            img_keys = [k for k in item.keys() if "image" in k.lower() or "patch" in k.lower()]
            if img_keys:
                img = item[img_keys[0]]
            else:
                continue
                
        # Extract text/caption
        if "caption" in item:
            captions = item["caption"]
        elif "text" in item:
            captions = item["text"]
        elif "annotations" in item:
            captions = item["annotations"]
        else:
            # Fallback
            txt_keys = [k for k in item.keys() if "text" in k.lower() or "caption" in k.lower()]
            if txt_keys:
                captions = item[txt_keys[0]]
            else:
                captions = str(item)
                
        # Save image locally
        img_name = f"ben_{i:05d}.jpg"
        img_path = os.path.join(images_dir, img_name)
        
        # Ensure it's an RGB PIL Image
        if not isinstance(img, Image.Image):
            # If it's a tensor or array, try converting
            import numpy as np
            if isinstance(img, list) or isinstance(img, np.ndarray):
                img = Image.fromarray(np.array(img).astype('uint8'))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img.save(img_path)
        
        # Extract a single caption
        if isinstance(captions, list) and len(captions) > 0:
            caption = captions[0]
        else:
            caption = str(captions)
            
        data.append({
            "image_path": img_path,
            "caption": caption
        })
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{num_samples} images...")
            
    df = pd.DataFrame(data)
    csv_path = os.path.join(base_dir, "metadata.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Dataset preparation complete!")
    print(f"Images saved to: {images_dir}")
    print(f"Metadata saved to: {csv_path}")
    
    return df

def setup_dataset():
    """Entry point for setting up the real dataset"""
    return download_and_prepare_bigearthnet(num_samples=500)

if __name__ == "__main__":
    setup_dataset()
