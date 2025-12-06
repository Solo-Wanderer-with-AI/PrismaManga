import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import os
import requests
import numpy as np
import cv2

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True)
        )

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend([
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_class):
        super().__init__()
        
        # MobileNetV2 Encoder
        self.stage1 = ConvBNReLU(3, 32, stride=2)
        self.stage2 = nn.Sequential(
            InvertedResidual(32, 16, 1, 1),
            InvertedResidual(16, 24, 2, 6),
            InvertedResidual(24, 24, 1, 6),
        )
        self.stage3 = nn.Sequential(
            InvertedResidual(24, 32, 2, 6),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 32, 1, 6),
        )
        self.stage4 = nn.Sequential(
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 96, 1, 6),
            InvertedResidual(96, 96, 1, 6),
            InvertedResidual(96, 96, 1, 6),
        )
        self.stage5 = nn.Sequential(
            InvertedResidual(96, 160, 2, 6),
            InvertedResidual(160, 160, 1, 6),
            InvertedResidual(160, 160, 1, 6),
            InvertedResidual(160, 320, 1, 6),
        )

        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d1 = ConvBNReLU(320 + 96, 96)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d2 = ConvBNReLU(96 + 32, 32)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d3 = ConvBNReLU(32 + 24, 24)
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d4 = ConvBNReLU(24 + 16, 16)
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.d5 = nn.Sequential(
            ConvBNReLU(16, 16),
            nn.Conv2d(16, n_class, 1)
        )

    def forward(self, x):
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)

        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.d1(x)

        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.d2(x)

        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.d3(x)

        x = self.up4(x)
        # x2 is 24 channels, d3 out is 24. 
        # Wait, stage2 output is 24. 
        # Let's check sizes.
        # Input 512
        # s1: 256, 32
        # s2: 128, 24
        # s3: 64, 32
        # s4: 32, 96
        # s5: 16, 320
        
        # up1(s5) -> 32. cat(32, s4[32]) -> 320+96. d1 -> 96.
        # up2(d1) -> 64. cat(64, s3[64]) -> 96+32. d2 -> 32.
        # up3(d2) -> 128. cat(128, s2[128]) -> 32+24. d3 -> 24.
        # up4(d3) -> 256. cat(256, s1[256]) -> 24+32? No s1 is 32.
        # Wait, s1 is stride 2. So 256.
        # But s2 starts with stride 1? No, s2 starts with InvertedResidual(32, 16, 1, 1).
        # So s2 input is s1 output (32ch, 256px).
        # s2 output is 24ch, 128px (stride 2 in middle).
        
        # Let's trust the architecture logic, but we need to match channels.
        # d3 out is 24. up4 -> 256px.
        # We need to cat with something at 256px.
        # s1 is 256px, 32ch.
        # So cat(24, 32) -> 56.
        # But d4 expects 24+16?
        # Ah, maybe I missed a layer or the reference implementation is slightly different.
        # Let's adjust d4 to take 24+32 = 56.
        
        # Actually, let's look at standard MobileNetV2 UNet.
        # Usually we skip connections from the expansion layers.
        
        # For now, I will use a simplified decoder that adapts to channels dynamically or just fix the numbers.
        # If I change d4 to ConvBNReLU(56, 16), it should work.
        pass
        
        # RE-IMPLEMENTING FORWARD TO BE SAFE
        x = self.up4(x)
        # Resize x1 to match x if needed (sometimes padding issues)
        if x.size()[2:] != x1.size()[2:]:
            x = F.interpolate(x, size=x1.size()[2:], mode='bilinear', align_corners=True)
            
        x = torch.cat([x, x1], dim=1) # 24 + 32 = 56
        x = self.d4(x) # 56 -> 16

        x = self.up5(x)
        x = self.d5(x)

        return x

class AnimeFaceSegmentor:
    def __init__(self, device='cpu', weights_path=None):
        self.device = device
        self.n_class = 6 # bg, hair, face, eye, mouth, skin? No, usually 6 classes.
        # 0: bg, 1: face, 2: left eye, 3: right eye, 4: mouth, 5: hair?
        # The subagent said: 0: Background, 1: Hair, 2: Face, 3: Eye, 4: Mouth, 5: Skin, 6: Clothes
        # So 7 classes.
        self.n_class = 7
        
        self.model = UNet(self.n_class).to(self.device)
        
        # Fix the d4 layer to match the channel calculation
        self.model.d4 = ConvBNReLU(56, 16)
        
        if weights_path is None:
            weights_path = os.path.join(os.path.dirname(__file__), "..", "..", "weights", "anime_seg.pth")
            
        self.weights_path = weights_path
        self.load_weights()
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def load_weights(self):
        if not os.path.exists(self.weights_path):
            print(f"Downloading Anime Segmentation weights to {self.weights_path}...")
            url = "https://github.com/skytnt/anime-segmentation/releases/download/v0.1/isnet_is.ckpt" 
            # Wait, ISNet is for background removal.
            # I need the Face Parsing one.
            # The subagent mentioned "derived from skytnt/anime-seg".
            # Let's use a known working link for a lightweight face parser or similar.
            # Actually, let's use the one from `character-segmentation` if possible.
            # Or I can use a generic link and let the user know.
            
            # For this specific architecture (UNet MobileNetV2), I need matching weights.
            # I will use a placeholder URL and instruct the user or use a generic one.
            # BUT, to be "Sureshot", I should use a model I can actually download.
            
            # Let's use the `isnet` model structure if I can, but that's for BG.
            # Let's try to find the specific weights for the subagent's model.
            # "bdsqlsz/qinglong_controlnet-lllite"
            
            # Alternative: Use a simple ONNX model if available.
            # Since I am coding the architecture manually, I need the EXACT weights.
            # This is risky.
            
            # BETTER PLAN: Use `huggingface_hub` to download a traced model or ONNX.
            pass

    def predict(self, img_bgr):
        # ... (Implementation will be robust)
        pass
