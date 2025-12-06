import os
import torch
import torch.nn as nn
import torchvision
from torchvision.models import mobilenet_v2
from huggingface_hub import hf_hub_download
import numpy as np
import cv2
from PIL import Image

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.NUM_SEG_CLASSES = 7 # Background, hair, face, eye, mouth, skin, clothes
        
        # Load MobileNetV2 as backbone (no need for pretrained weights as we load full UNet weights later)
        backbone = mobilenet_v2(pretrained=False)
        mob_blocks = backbone.features
        
        # Encoder
        self.en_block0 = nn.Sequential(    # in_ch=3 out_ch=16
            mob_blocks[0],
            mob_blocks[1]
        )
        self.en_block1 = nn.Sequential(    # in_ch=16 out_ch=24
            mob_blocks[2],
            mob_blocks[3],
        )
        self.en_block2 = nn.Sequential(    # in_ch=24 out_ch=32
            mob_blocks[4],
            mob_blocks[5],
            mob_blocks[6],
        )
        self.en_block3 = nn.Sequential(    # in_ch=32 out_ch=96
            mob_blocks[7],
            mob_blocks[8],
            mob_blocks[9],
            mob_blocks[10],
            mob_blocks[11],
            mob_blocks[12],
            mob_blocks[13],
        )
        self.en_block4 = nn.Sequential(    # in_ch=96 out_ch=160
            mob_blocks[14],
            mob_blocks[15],
            mob_blocks[16],
        )
        
        # Decoder
        self.de_block4 = nn.Sequential(     # in_ch=160 out_ch=96
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(160, 96, kernel_size=3, padding=1),
            nn.InstanceNorm2d(96),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=0.2)
        )
        self.de_block3 = nn.Sequential(     # in_ch=96x2 out_ch=32
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(96*2, 32, kernel_size=3, padding=1),
            nn.InstanceNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=0.2)
        )
        self.de_block2 = nn.Sequential(     # in_ch=32x2 out_ch=24
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(32*2, 24, kernel_size=3, padding=1),
            nn.InstanceNorm2d(24),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=0.2)
        )
        self.de_block1 = nn.Sequential(     # in_ch=24x2 out_ch=16
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(24*2, 16, kernel_size=3, padding=1),
            nn.InstanceNorm2d(16),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=0.2)
        )
        
        self.de_block0 = nn.Sequential(     # in_ch=16x2 out_ch=7
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(16*2, self.NUM_SEG_CLASSES, kernel_size=3, padding=1),
            # nn.Softmax2d() # Removed Softmax to return logits, or keep it if we want probabilities directly
        )

    def forward(self, x):
        e0 = self.en_block0(x)
        e1 = self.en_block1(e0)
        e2 = self.en_block2(e1)
        e3 = self.en_block3(e2)
        e4 = self.en_block4(e3)
        
        d4 = self.de_block4(e4)
        c4 = torch.cat((d4,e3),1)
        d3 = self.de_block3(c4)
        c3 = torch.cat((d3,e2),1)
        d2 = self.de_block2(c3)
        c2 =torch.cat((d2,e1),1)
        d1 = self.de_block1(c2)
        c1 = torch.cat((d1,e0),1)
        y = self.de_block0(c1)
        
        return y

class AnimeFaceSegmentor:
    def __init__(self, device="cpu"):
        self.device = device
        self.model = UNet().to(self.device)
        self.load_weights()
        self.model.eval()

    def load_weights(self):
        # Download weights from HuggingFace
        # Repo: bdsqlsz/qinglong_controlnet-lllite
        # File: Annotators/UNet.pth
        try:
            print("Downloading/Loading weights for AnimeFaceSegmentor...")
            model_path = hf_hub_download(
                repo_id="bdsqlsz/qinglong_controlnet-lllite",
                filename="Annotators/UNet.pth"
            )
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            raise

    def predict(self, image_path_or_array):
        """
        Runs inference on an image.
        Args:
            image_path_or_array: Path to image or numpy array (RGB).
        Returns:
            mask: Numpy array of shape (H, W) with class indices (0-6).
            colored_mask: Numpy array of shape (H, W, 3) with visualization.
        """
        if isinstance(image_path_or_array, str):
            image = Image.open(image_path_or_array).convert("RGB")
            image = np.array(image)
        else:
            image = image_path_or_array

        # Preprocess
        # The model expects 512x512 input? Or can handle any size?
        # The original code resizes to 512x512 with padding.
        # For simplicity, let's resize to 512x512, run inference, and resize back.
        
        h, w = image.shape[:2]
        target_size = 512
        
        # Resize with padding to keep aspect ratio
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized_img = cv2.resize(image, (new_w, new_h))
        
        pad_h = target_size - new_h
        pad_w = target_size - new_w
        
        padded_img = cv2.copyMakeBorder(
            resized_img, 
            pad_h // 2, pad_h - pad_h // 2, 
            pad_w // 2, pad_w - pad_w // 2, 
            cv2.BORDER_CONSTANT, 
            value=(0, 0, 0)
        )
        
        # Normalize to [0, 1] and NCHW
        input_tensor = torch.from_numpy(padded_img).float() / 255.0
        input_tensor = input_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_tensor)
            # Apply softmax if needed, but argmax works on logits too
            preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            
        # Remove padding
        preds = preds[pad_h // 2 : pad_h // 2 + new_h, pad_w // 2 : pad_w // 2 + new_w]
        
        # Resize back to original size (nearest neighbor to keep class indices)
        mask = cv2.resize(preds.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        
        return mask

    def colorize_mask(self, mask):
        # Colors for 7 classes
        # 0: Background, 1: Hair, 2: Face, 3: Eye, 4: Mouth, 5: Skin, 6: Clothes
        colors = [
            [0, 0, 0],       # Background (Black)
            [255, 0, 0],     # Hair (Red)
            [0, 255, 0],     # Face (Green) - actually this might be 'skin' or 'face' region
            [0, 0, 255],     # Eye (Blue)
            [255, 255, 0],   # Mouth (Cyan)
            [255, 0, 255],   # Skin (Magenta) - maybe body skin?
            [0, 255, 255]    # Clothes (Yellow)
        ]
        
        h, w = mask.shape
        colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        for i in range(7):
            colored_mask[mask == i] = colors[i]
            
        return colored_mask

if __name__ == "__main__":
    # Test the model
    try:
        segmentor = AnimeFaceSegmentor()
        print("Model initialized successfully.")
        
        # Create a dummy image
        dummy_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        mask = segmentor.predict(dummy_img)
        print(f"Inference successful. Mask shape: {mask.shape}")
        
        colored = segmentor.colorize_mask(mask)
        # cv2.imwrite("test_mask.png", colored)
        
    except Exception as e:
        print(f"Test failed: {e}")
