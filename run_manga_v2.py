import sys
import os
import argparse
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Add the cloned repo to python path
repo_path = os.path.join(os.path.dirname(__file__), 'Manga-Colorization-v2')
if repo_path not in sys.path:
    sys.path.append(repo_path)

try:
    from colorizator import MangaColorizator
except ImportError:
    print("Error: Could not import MangaColorizator.")
    print(f"Please ensure you have cloned the repository into '{repo_path}'")
    print("Run: git clone https://github.com/qweasdd/Manga-Colorization-v2.git")
    sys.exit(1)

def process_image(image_path, save_path, use_gpu=False):
    if use_gpu and torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    
    print(f"Using device: {device}")

    # Paths to weights
    generator_path = os.path.join(repo_path, 'networks', 'generator.zip')
    extractor_path = os.path.join(repo_path, 'networks', 'extractor.pth')
    
    if not os.path.exists(generator_path):
        print(f"Error: Generator weights not found at {generator_path}")
        print("Please download them from the link in MANGA_COLORIZATION_V2_README.md")
        return

    # Initialize colorizer
    try:
        # The class might expect paths.
        colorizer = MangaColorizator(device, generator_path=generator_path, extractor_path=extractor_path)
    except Exception as e:
        print(f"Error initializing model: {e}")
        print("Ensure you have 'extractor.pth' in the networks folder if required.")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Set image
    # args.size default is 576
    try:
        # We disable denoise for simplicity, enable if you have denoiser weights
        colorizer.set_image(image, size=576, apply_denoise=False) 
        result = colorizer.colorize()
    except Exception as e:
        print(f"Error during inference: {e}")
        return

    # Save result
    plt.imsave(save_path, result)
    print(f"Saved colorized image to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to input image")
    parser.add_argument("-o", "--output", required=True, help="Path to save output image")
    parser.add_argument("-g", "--gpu", action="store_true", help="Use GPU")
    args = parser.parse_args()
    
    process_image(args.input, args.output, args.gpu)
