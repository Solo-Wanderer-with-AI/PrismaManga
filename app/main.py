import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uuid
import io
import os
import requests
from contextlib import asynccontextmanager
import torch
from torchvision import models, transforms
from app.core.engine import MangaV2Model

# In-memory storage for jobs
JOBS = {}

class Hint(BaseModel):
    x: int
    y: int
    color: List[int] # BGR
    radius: int

class RecolorizeRequest(BaseModel):
    job_id: str
    hints: List[Hint]

class RefineRequest(BaseModel):
    job_id: str
    x: int
    y: int
    color: str # Hex code like "#RRGGBB"
    tolerance: int = 10

class ColorizationModel:
    def __init__(self):
        self.loaded = False
        self.load_error = None
        self.net = None
        self.pts_in_hull = None
        self.segmentation_model = None
        # Point to weights folder in project root
        self.model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights"))
        self.prototxt_path = os.path.join(self.model_dir, "colorization_deploy_v2.prototxt")
        self.model_path = os.path.join(self.model_dir, "colorization_release_v2.caffemodel")
        self.kernel_path = os.path.join(self.model_dir, "pts_in_hull.npy")
        
        # New Manga V2 Model
        self.manga_v2 = None
        self.use_manga_v2 = False

    def download_file(self, url, path):
        if not os.path.exists(path):
            print(f"Downloading {os.path.basename(path)}...")
            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()
                with open(path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded {os.path.basename(path)}.")
            except Exception as e:
                print(f"Error downloading {path}: {e}")
                if os.path.exists(path):
                    os.remove(path) # Remove partial file
                raise

    def load(self):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        # Try loading Manga V2 first
        try:
            print("Attempting to load Manga V2 model...")
            self.manga_v2 = MangaV2Model()
            self.manga_v2.load()
            self.use_manga_v2 = True
            self.loaded = True
            print("Manga V2 model loaded successfully.")
        except Exception as e:
            print(f"Manga V2 model not available: {e}")
            print("Falling back to Zhang et al. (2016)...")
            self.use_manga_v2 = False

        if not self.use_manga_v2:
            # URLs for the models (Zhang et al. ECCV 2016)
            # Using 'caffe' branch as master has changed
            proto_url = "https://raw.githubusercontent.com/richzhang/colorization/caffe/models/colorization_deploy_v2.prototxt"
            model_url = "https://www.dropbox.com/s/dx0qvhhp5hbcx7z/colorization_release_v2.caffemodel?dl=1" 
            kernel_url = "https://raw.githubusercontent.com/richzhang/colorization/caffe/resources/pts_in_hull.npy"

            try:
                self.download_file(proto_url, self.prototxt_path)
                self.download_file(kernel_url, self.kernel_path)
                
                if not os.path.exists(self.model_path):
                    print("Downloading model weights (129MB)... this may take a while.")
                    self.download_file(model_url, self.model_path)

                print("Loading Caffe Model...")
                self.net = cv2.dnn.readNetFromCaffe(self.prototxt_path, self.model_path)
                self.pts_in_hull = np.load(self.kernel_path)

                # Add cluster centers as 1x1 convolutions to the model
                class8 = self.net.getLayerId("class8_ab")
                conv8 = self.net.getLayerId("conv8_313_rh")
                pts = self.pts_in_hull.transpose().reshape(2, 313, 1, 1)
                self.net.getLayer(class8).blobs = [pts.astype("float32")]
                self.net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

                print("Loading Segmentation Model (DeepLabV3)...")
                self.segmentation_model = models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
                self.segmentation_model.eval()
                
                # Load Anime Face Cascade
                self.anime_face_cascade = cv2.CascadeClassifier(os.path.join(self.model_dir, "lbpcascade_animeface.xml"))

                self.loaded = True
                self.load_error = None
                print("Models Loaded Successfully.")
            except Exception as e:
                self.load_error = str(e)
                print(f"Failed to load model: {e}")
                print("Please ensure internet connection is available to download model files on first run.")

    def generate_smart_hints(self, img):
        """
        Uses Anime Face Detection + Heuristics to generate consistent hints.
        """
        hints = []
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Detect Anime Faces
        if hasattr(self, 'anime_face_cascade') and not self.anime_face_cascade.empty():
            faces = self.anime_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            
            for (x, y, w_face, h_face) in faces:
                # Face Center (Skin)
                cx, cy = x + w_face // 2, y + h_face // 2
                hints.append(Hint(x=cx, y=cy, color=[180, 200, 255], radius=10)) # Light Skin
                
                # Hair (Above Face)
                # Heuristic: Hair is usually above the face box
                hair_y = max(0, y - h_face // 4)
                hair_x = cx
                # Check if it's not white (background)
                if gray[hair_y, hair_x] < 250:
                    hints.append(Hint(x=hair_x, y=hair_y, color=[100, 100, 100], radius=15)) # Dark Grey Hair (Neutral)
                
                # Clothes (Below Face)
                clothes_y = min(h - 1, y + h_face + h_face // 2)
                clothes_x = cx
                if gray[clothes_y, clothes_x] < 250:
                     hints.append(Hint(x=clothes_x, y=clothes_y, color=[100, 50, 50], radius=20)) # Dark Blue/Red Clothes

        # 2. Fallback to DeepLab for non-anime objects (Backgrounds)
        if self.segmentation_model is not None:
            # Preprocess for PyTorch
            input_tensor = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(520),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])(img).unsqueeze(0)

            with torch.no_grad():
                output = self.segmentation_model(input_tensor)['out'][0]
            
            output_predictions = output.argmax(0).byte().cpu().numpy()
            output_predictions = cv2.resize(output_predictions, (w, h), interpolation=cv2.INTER_NEAREST)

            # COCO Classes of interest
            class_colors = {
                58: [34, 139, 34], # Potted Plant -> Forest Green
                15: [0, 255, 255], # Bird -> Yellow
            }
            
            for cls_idx, color in class_colors.items():
                mask = (output_predictions == cls_idx).astype(np.uint8) * 255
                if np.any(mask):
                    grid_size = 80
                    for y_grid in range(0, h, grid_size):
                        for x_grid in range(0, w, grid_size):
                            if mask[y_grid, x_grid] > 0:
                                hints.append(Hint(x=x_grid, y=y_grid, color=color, radius=20))

        return hints

    def process(self, img, hints=None):
        if not self.loaded:
            print("Model not loaded, returning grayscale.")
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            return img

        # Generate Smart Hints if none provided (or mix them?)
        # Let's mix them. Smart hints provide base, User hints override.
        smart_hints = self.generate_smart_hints(img)
        if hints is None:
            hints = []
        
        # Combine hints (User hints come last to override)
        all_hints = smart_hints + hints

        colorized = None

        if self.use_manga_v2:
            # Use Manga V2 Model
            try:
                colorized = self.manga_v2.process(img)
            except Exception as e:
                print(f"Error running Manga V2: {e}. Falling back to old model if available.")
                # Fallback logic could go here, but for now just raise or return original
                # If fallback is needed, we need to ensure self.net is loaded.
                # But self.load() only loads one or the other.
                # So we just return grayscale or raise.
                pass
        
        if colorized is None:
            # Preprocessing (Old Model)
            original_h, original_w = img.shape[:2]
            
            # Normalize and convert to LAB
            scaled = img.astype("float32") / 255.0
            lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

            # Resize for the network (Higher resolution = better details)
            # We preserve aspect ratio and target a max dimension of 600px
            # (Standard is 224x224, but that is too blurry for manga)
            max_dim = 600
            scale = max_dim / max(original_h, original_w)
            new_w = int(original_w * scale)
            new_h = int(original_h * scale)
            
            resized_lab = cv2.resize(lab, (new_w, new_h))
            L = cv2.split(resized_lab)[0]
            L -= 50.0 # Mean subtraction

            # Predict
            self.net.setInput(cv2.dnn.blobFromImage(L))
            ab = self.net.forward()[0, :, :, :].transpose((1, 2, 0))

            # Resize ab back to original image size
            ab = cv2.resize(ab, (original_w, original_h))

            # Combine with original L
            L_orig = cv2.split(lab)[0]
            colorized = np.concatenate((L_orig[:, :, np.newaxis], ab), axis=2)

            # Convert back to BGR
            colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
            colorized = np.clip(colorized, 0, 1)
            colorized = (255 * colorized).astype("uint8")

        # Apply Hints if any (Blend hints on top of AI result)
        if all_hints:
            hint_map = np.zeros_like(img)
            hint_mask = np.zeros(img.shape[:2], dtype=np.uint8)
            
            for hint in all_hints:
                cv2.circle(hint_map, (hint.x, hint.y), hint.radius, tuple(hint.color), -1)
                cv2.circle(hint_mask, (hint.x, hint.y), hint.radius, 255, -1)
                
            hint_map_blurred = cv2.GaussianBlur(hint_map, (101, 101), 0)
            hint_mask_blurred = cv2.GaussianBlur(hint_mask, (101, 101), 0)
            
            hint_mask_norm = hint_mask_blurred.astype(float) / 255.0
            hint_mask_3c = cv2.merge([hint_mask_norm, hint_mask_norm, hint_mask_norm])
            
            # Blend: AI Result * (1 - mask) + Hint * mask
            colorized = (colorized.astype(float) * (1 - hint_mask_3c) + hint_map_blurred.astype(float) * hint_mask_3c).astype(np.uint8)

        return colorized

# Global instance
model_runner = ColorizationModel()

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_runner.load()
    yield

app = FastAPI(lifespan=lifespan)

# Mount static files
# We assume the app is run from the project root
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse('app/static/index.html')

@app.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": model_runner.loaded}

@app.post("/colorize")
async def colorize_image(file: UploadFile):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    if not model_runner.loaded:
        # Try to load if not loaded (e.g. failed first time)
        # model_runner.load()
        if not model_runner.loaded:
             detail = "Model is loading..."
             if model_runner.load_error:
                 detail = f"Model failed to load: {model_runner.load_error}"
             raise HTTPException(status_code=503, detail=detail)

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
             raise HTTPException(status_code=400, detail="Could not decode image")

        # Resize if > 1024px
        height, width = img.shape[:2]
        max_dim = 1024
        if max(height, width) > max_dim:
            scale = max_dim / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)

        # Store original image and initial result
        job_id = str(uuid.uuid4())
        
        final_img = model_runner.process(img)
        
        JOBS[job_id] = {
            "original": img,
            "current": final_img
        }

        is_success, buffer = cv2.imencode(".png", final_img)
        if not is_success:
             raise HTTPException(status_code=500, detail="Could not encode image")
             
        # Return job_id in headers or response? 
        # The current frontend expects just the image blob.
        # We should return the job_id in a header so the frontend can grab it.
        headers = {"X-Job-ID": job_id}
        return Response(content=buffer.tobytes(), media_type="image/png", headers=headers)

    except Exception as e:
        print(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/refine")
async def refine_image(request: RefineRequest):
    try:
        if request.job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Job not found")
        
        job_data = JOBS[request.job_id]
        original = job_data["original"]
        current = job_data["current"]
        
        # Parse color
        hex_color = request.color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        target_color_bgr = (b, g, r) # OpenCV uses BGR
        
        # Smart Fill Logic
        # 1. Create mask from Original (Grayscale/Luminance) to respect lines
        if len(original.shape) == 3:
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        else:
            gray = original
            
        h, w = gray.shape[:2]
        mask = np.zeros((h+2, w+2), np.uint8)
        
        # Flood fill on the grayscale image to find the region
        # We use a copy because floodFill modifies the image
        gray_flood = gray.copy()
        
        # Flags: 4-connectivity, write to mask, fill mask with 255
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        
        # Tolerance
        loDiff = (request.tolerance,) * 3
        upDiff = (request.tolerance,) * 3
        
        # We need to ensure seed point is within bounds
        if request.x < 0 or request.x >= w or request.y < 0 or request.y >= h:
             raise HTTPException(status_code=400, detail="Coordinates out of bounds")

        cv2.floodFill(gray_flood, mask, (request.x, request.y), 0, loDiff=request.tolerance, upDiff=request.tolerance, flags=flags)
        
        # The mask now has the region set to 255. 
        # Crop the mask to remove the extra border
        region_mask = mask[1:-1, 1:-1]
        
        # 2. Apply color to the 'current' image in that region
        # We want to preserve the luminance of the 'current' image (which has the AI shading)
        # but change the hue/saturation to the target color.
        
        # Convert current image to LAB
        current_lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(current_lab)
        
        # Create a target color image
        target_bgr_img = np.zeros((1, 1, 3), dtype=np.uint8)
        target_bgr_img[0, 0] = target_color_bgr
        target_lab_img = cv2.cvtColor(target_bgr_img, cv2.COLOR_BGR2LAB)
        target_l, target_a, target_b = cv2.split(target_lab_img)
        
        # Update A and B channels where mask is set
        # We can also blend the L channel if we want to force the brightness, 
        # but usually for recoloring we keep the underlying texture (L).
        
        # However, if the area was white/black, L might be extreme.
        # Let's just replace A and B.
        
        A = np.where(region_mask == 255, target_a[0,0], A)
        B = np.where(region_mask == 255, target_b[0,0], B)
        
        # Merge back
        updated_lab = cv2.merge([L, A, B])
        updated_bgr = cv2.cvtColor(updated_lab, cv2.COLOR_LAB2BGR)
        
        # Update the current image in the job
        JOBS[request.job_id]["current"] = updated_bgr
        
        is_success, buffer = cv2.imencode(".png", updated_bgr)
        if not is_success:
            raise HTTPException(status_code=500, detail="Could not encode image")
            
        return Response(content=buffer.tobytes(), media_type="image/png")

    except Exception as e:
        print(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recolorize")
async def recolorize(request: RecolorizeRequest):
    if request.job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found. Please upload image again.")
    
    if not model_runner.loaded:
        raise HTTPException(status_code=503, detail="Model is loading, please wait")

    try:
        img = JOBS[request.job_id]["original"]
        final_img = model_runner.process(img, hints=request.hints)
        
        is_success, buffer = cv2.imencode(".png", final_img)
        if not is_success:
            raise HTTPException(status_code=500, detail="Could not encode image")
            
        return Response(content=buffer.tobytes(), media_type="image/png")
        
    except Exception as e:
        print(f"Error recolorizing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
