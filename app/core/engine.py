import sys
import os
import torch
import numpy as np
import cv2

# Add the submodule to path
current_dir = os.path.dirname(os.path.abspath(__file__))
# Go up two levels to root, then into vendor
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
manga_v2_dir = os.path.join(project_root, "vendor", "manga_colorization_v2")

if manga_v2_dir not in sys.path:
    sys.path.append(manga_v2_dir)

try:
    from colorizator import MangaColorizator
    from utils.utils import resize_pad
except ImportError:
    print("Could not import MangaColorizator. Make sure the submodule is present.")
    MangaColorizator = None

class MangaV2Model:
    def __init__(self, device=None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model = None
        self.generator_path = os.path.join(manga_v2_dir, 'networks', 'generator.zip')
        # Extractor path is required by constructor but unused for inference if generator has full weights
        self.extractor_path = os.path.join(manga_v2_dir, 'networks', 'extractor.pth') 
        
    def load(self):
        if not os.path.exists(self.generator_path):
            raise FileNotFoundError(f"Manga V2 generator weights not found at {self.generator_path}")
            
        if MangaColorizator is None:
             raise ImportError("MangaColorizator class not available. Check if manga-colorization-v2 repo is cloned correctly.")

        print(f"Loading Manga V2 model on {self.device}...")
        # We pass absolute paths.
        self.model = MangaColorizator(self.device, self.generator_path, self.extractor_path)
        print(f"Manga V2 model loaded.")

    def get_smart_mask(self, img_bgr, x, y, tolerance=60):
        """
        Generates a segment mask using Edge-Guided Flood Fill (Magic Wand).
        It detects manga lines (edges) and uses them as barriers, allowing high-tolerance
        filling of gradients/shading within those lines.
        """
        h, w = img_bgr.shape[:2]
        
        # 1. Edge Detection (The "Lines")
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # Blur slightly before edge detection to reduce noise/texture
        blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # Canny Edge Detection: Thresholds might need tuning, but 50/150 is standard
        edges = cv2.Canny(blurred_gray, 50, 150)
        
        # Dilate edges to close gaps and make robust barriers
        kernel = np.ones((3, 3), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)
        
        # 2. Prepare Flood Fill Mask
        # Mask must be 2 pixels larger than image
        mask = np.zeros((h+2, w+2), np.uint8)
        
        # Copy edges into mask (offset by 1)
        # We set edges to 1. FloodFill treats non-zero as barrier.
        # We will fill with 255.
        mask[1:-1, 1:-1] = np.where(edges_dilated > 0, 1, 0).astype(np.uint8)
        
        # 3. Check if click is on an edge
        # If user clicks exactly on a line, the mask is 1 there. FloodFill won't start.
        # We try to find a neighbor that is not a line.
        if mask[y+1, x+1] > 0:
            found = False
            # Search small radius
            for r in range(1, 4):
                for dx in range(-r, r+1):
                    for dy in range(-r, r+1):
                        nx, ny = x+dx, y+dy
                        if 0 <= nx < w and 0 <= ny < h:
                            if mask[ny+1, nx+1] == 0:
                                x, y = nx, ny
                                found = True
                                break
                    if found: break
                if found: break
            if not found:
                return None # Clicked on a dense edge area
        
        # 4. Flood Fill
        # We fill on the blurred image to be even more robust to texture
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        
        # High tolerance allows filling across shadows/highlights
        # But the Edge Mask prevents leaking into other regions
        try:
            cv2.floodFill(blurred_gray, mask, (x, y), 0, loDiff=(tolerance,)*3, upDiff=(tolerance,)*3, flags=flags)
        except:
            return None
            
        # 5. Extract Result
        # The mask has 255 where we filled, 1 where edges were, 0 elsewhere.
        region_mask = mask[1:-1, 1:-1]
        final_mask = np.where(region_mask == 255, 255, 0).astype(np.uint8)
        
        # 6. Post-process
        # Dilate the result slightly to overlap the lines (prevents halos)
        final_mask = cv2.dilate(final_mask, kernel, iterations=1)
        
        return final_mask

    def process(self, img_bgr, hints=None):
        try:
            if self.model is None:
                self.load()
                
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            # Determine size
            h, w = img_rgb.shape[:2]
            max_dim = max(h, w)
            size = int(round(max_dim / 32) * 32)
            if size < 576: size = 576
            
            # 1. Resize Main Image
            img_resized, pad = self.resize_pad_rgb(img_rgb, size)
            
            # 2. Set Image in Model
            from torchvision.transforms import ToTensor
            transform = ToTensor()
            
            img_gray_resized = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
            img_gray_resized = np.expand_dims(img_gray_resized, 2)
            
            self.model.current_pad = pad
            self.model.current_image = transform(img_gray_resized).unsqueeze(0).to(self.model.device)
            self.model.current_hint = torch.zeros(1, 4, self.model.current_image.shape[2], self.model.current_image.shape[3]).float().to(self.model.device)
            
            if hints:
                hint_map = np.zeros_like(img_rgb)
                mask_map = np.zeros((h, w), dtype=np.uint8)
                
                for hint in hints:
                    color_rgb = hint.color[::-1]
                    
                    # Try to get a smart segment mask
                    segment_mask = self.get_smart_mask(img_bgr, hint.x, hint.y)
                    
                    # Validate mask
                    if segment_mask is not None and np.sum(segment_mask == 255) > 100:
                        # Success: Use the segment
                        hint_map[segment_mask == 255] = color_rgb
                        mask_map[segment_mask == 255] = 255
                    else:
                        # Fallback: Use a large circle (radius 15) to ensure visibility
                        # If the smart detection failed, the user likely clicked a tricky spot.
                        # A larger dot is better than nothing.
                        cv2.circle(hint_map, (hint.x, hint.y), max(hint.radius, 15), color_rgb, -1)
                        cv2.circle(mask_map, (hint.x, hint.y), max(hint.radius, 15), 255, -1)
                
                # Resize hint/mask
                hint_map_resized, _ = self.resize_pad_rgb(hint_map, size)
                mask_map_resized, _ = self.resize_pad_rgb(mask_map, size)
                
                if len(mask_map_resized.shape) == 3:
                    mask_map_resized = mask_map_resized[:, :, 0]
                    
                mask_map_resized = mask_map_resized.astype(np.float32) / 255.0
                
                self.model.update_hint(hint_map_resized, mask_map_resized)

            result = self.model.colorize()
            
            # result is numpy array in [0, 1], RGB
            # Convert back to BGR [0, 255]
            result_bgr = (result * 255).clip(0, 255).astype(np.uint8)
            result_bgr = cv2.cvtColor(result_bgr, cv2.COLOR_RGB2BGR)
            
            # Resize back
            if result_bgr.shape[:2] != (h, w):
                result_bgr = cv2.resize(result_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            
            return result_bgr
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

    def resize_pad_rgb(self, img, size=256):
        # Custom resize_pad that preserves 3 channels
        if len(img.shape) == 2:
            img = np.expand_dims(img, 2)
            
        if img.shape[2] == 1:
            img = np.repeat(img, 3, 2)
            
        if img.shape[2] == 4:
            img = img[:, :, :3]

        pad = None        
                
        if (img.shape[0] < img.shape[1]):
            height = img.shape[0]
            ratio = height / (size * 1.5)
            width = int(np.ceil(img.shape[1] / ratio))
            img = cv2.resize(img, (width, int(size * 1.5)), interpolation = cv2.INTER_AREA)

            new_width = width + (32 - width % 32)
            pad = (0, new_width - width)
            img = np.pad(img, ((0, 0), (0, pad[1]), (0, 0)), 'maximum')
        else:
            width = img.shape[1]
            ratio = width / size
            height = int(np.ceil(img.shape[0] / ratio))
            img = cv2.resize(img, (size, height), interpolation = cv2.INTER_AREA)

            new_height = height + (32 - height % 32)
            pad = (new_height - height, 0)
            img = np.pad(img, ((0, pad[0]), (0, 0), (0, 0)), 'maximum')
            
        if (img.dtype == 'float32'):
            np.clip(img, 0, 1, out = img)

        return img, pad

