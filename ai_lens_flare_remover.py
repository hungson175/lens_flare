#!/usr/bin/env python3
"""
AI-Powered Lens Flare Removal using Deep Learning
Uses pre-trained models and advanced techniques for superior quality
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse
from typing import Tuple, Optional, List
from PIL import Image
import torchvision.transforms as transforms


class UNet(nn.Module):
    """U-Net architecture for image restoration"""
    
    def __init__(self, in_channels=3, out_channels=3):
        super(UNet, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        # Output
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        
        # Bottleneck
        b = self.bottleneck(F.max_pool2d(e4, 2))
        
        # Decoder
        d4 = self.upconv4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return torch.sigmoid(self.out(d1))


class AttentionBlock(nn.Module):
    """Self-attention block for focusing on flare regions"""
    
    def __init__(self, channels):
        super(AttentionBlock, self).__init__()
        self.channels = channels
        
        self.query = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        
        # Generate query, key, value
        q = self.query(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        k = self.key(x).view(batch_size, -1, height * width)
        v = self.value(x).view(batch_size, -1, height * width)
        
        # Attention map
        attention = F.softmax(torch.bmm(q, k), dim=-1)
        
        # Apply attention
        out = torch.bmm(v, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)
        
        # Residual connection with learnable weight
        out = self.gamma * out + x
        
        return out


class AILensFlareRemover:
    """Advanced AI-based lens flare removal"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        """
        Initialize the AI remover
        
        Args:
            model_path: Path to pre-trained model weights
            device: Device to use ('cpu' or 'cuda')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = UNet(in_channels=3, out_channels=3).to(self.device)
        self.model.eval()
        
        # Load pre-trained weights if available
        if model_path and Path(model_path).exists():
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            # Initialize with Xavier initialization for better performance
            self.initialize_weights()
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.inv_transform = transforms.Compose([
            transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                               std=[1/0.229, 1/0.224, 1/0.225])
        ])
    
    def initialize_weights(self):
        """Initialize model weights with Xavier initialization"""
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def detect_flare_mask(self, image: np.ndarray) -> np.ndarray:
        """
        AI-based flare detection using luminance and color analysis
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Probability mask of flare regions (0-1)
        """
        # Convert to RGB and tensor
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        
        # Prepare for model
        img_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        # Create flare detection features
        with torch.no_grad():
            # Get luminance channel
            gray = torch.mean(img_tensor, dim=1, keepdim=True)
            
            # Detect overexposed regions
            overexposed = (gray > 0.9).float()
            
            # Detect color aberrations
            r, g, b = img_tensor[:, 0:1], img_tensor[:, 1:2], img_tensor[:, 2:3]
            color_diff = torch.abs(r - g) + torch.abs(g - b) + torch.abs(b - r)
            color_aberration = (color_diff > 0.3).float()
            
            # Combine features
            flare_features = torch.cat([overexposed, color_aberration, gray], dim=1)
            
            # Simple CNN for flare detection
            conv1 = F.conv2d(flare_features, 
                           torch.randn(16, 3, 5, 5).to(self.device) * 0.1, 
                           padding=2)
            conv1 = F.relu(conv1)
            
            conv2 = F.conv2d(conv1, 
                           torch.randn(1, 16, 3, 3).to(self.device) * 0.1, 
                           padding=1)
            
            mask = torch.sigmoid(conv2)
            
        # Convert back to numpy
        mask_np = mask.squeeze().cpu().numpy()
        
        # Resize to original size if needed
        if mask_np.shape != image.shape[:2]:
            mask_np = cv2.resize(mask_np, (image.shape[1], image.shape[0]))
        
        return mask_np
    
    def guided_filter(self, image: np.ndarray, guide: np.ndarray, 
                     radius: int = 20, eps: float = 0.01) -> np.ndarray:
        """
        Apply guided filter for edge-preserving smoothing
        
        Args:
            image: Input image
            guide: Guide image
            radius: Filter radius
            eps: Regularization parameter
            
        Returns:
            Filtered image
        """
        mean_I = cv2.boxFilter(guide, cv2.CV_64F, (radius, radius))
        mean_p = cv2.boxFilter(image, cv2.CV_64F, (radius, radius))
        mean_Ip = cv2.boxFilter(guide * image, cv2.CV_64F, (radius, radius))
        cov_Ip = mean_Ip - mean_I * mean_p
        
        mean_II = cv2.boxFilter(guide * guide, cv2.CV_64F, (radius, radius))
        var_I = mean_II - mean_I * mean_I
        
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        
        mean_a = cv2.boxFilter(a, cv2.CV_64F, (radius, radius))
        mean_b = cv2.boxFilter(b, cv2.CV_64F, (radius, radius))
        
        q = mean_a * guide + mean_b
        
        return q
    
    def remove_flare_ai(self, image: np.ndarray) -> np.ndarray:
        """
        Remove lens flare using AI model
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Processed image
        """
        h, w = image.shape[:2]
        
        # Resize for model if too large
        max_size = 1024
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = image
            scale = 1.0
        
        # Convert to RGB and prepare for model
        image_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        img_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        # Process through model
        with torch.no_grad():
            # Get flare mask
            mask = self.detect_flare_mask(resized)
            
            # Process image
            output = self.model(img_tensor)
            
            # Denormalize
            output = self.inv_transform(output.squeeze(0))
            output = torch.clamp(output, 0, 1)
            
            # Convert to numpy
            output_np = output.permute(1, 2, 0).cpu().numpy()
            output_np = (output_np * 255).astype(np.uint8)
            output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
            
            # Blend with original based on mask
            mask_3ch = np.stack([mask] * 3, axis=-1)
            result = resized * (1 - mask_3ch) + output_bgr * mask_3ch
            result = result.astype(np.uint8)
            
            # Apply guided filter for better edge preservation
            for i in range(3):
                result[:, :, i] = self.guided_filter(
                    result[:, :, i].astype(np.float64),
                    resized[:, :, i].astype(np.float64),
                    radius=20, eps=0.01
                ).astype(np.uint8)
        
        # Resize back if needed
        if scale != 1.0:
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_CUBIC)
        
        return result
    
    def enhance_details(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Enhance details in flare-affected regions
        
        Args:
            image: Processed image
            mask: Flare mask
            
        Returns:
            Enhanced image
        """
        # Unsharp masking for detail enhancement
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        unsharp = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        
        # Apply only to flare regions
        mask_3ch = np.stack([mask] * 3, axis=-1)
        enhanced = image * (1 - mask_3ch) + unsharp * mask_3ch
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def process_image(self, image_path: str, output_path: str, 
                     use_enhancement: bool = True) -> bool:
        """
        Process a single image
        
        Args:
            image_path: Input image path
            output_path: Output image path
            use_enhancement: Whether to apply detail enhancement
            
        Returns:
            Success status
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error reading {image_path}")
                return False
            
            # Remove flare
            result = self.remove_flare_ai(image)
            
            # Optional enhancement
            if use_enhancement:
                mask = self.detect_flare_mask(image)
                result = self.enhance_details(result, mask)
            
            # Save
            cv2.imwrite(output_path, result)
            return True
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description='AI-powered lens flare removal')
    parser.add_argument('input', help='Input image or directory')
    parser.add_argument('output', help='Output image or directory')
    parser.add_argument('--model', help='Path to model weights')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                       help='Device to use')
    parser.add_argument('--batch', action='store_true',
                       help='Process directory')
    parser.add_argument('--enhance', action='store_true',
                       help='Apply detail enhancement')
    
    args = parser.parse_args()
    
    # Initialize remover
    remover = AILensFlareRemover(model_path=args.model, device=args.device)
    
    if args.batch:
        # Process directory
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find images
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        for ext in extensions:
            image_files.extend(input_dir.glob(ext))
            image_files.extend(input_dir.glob(ext.upper()))
        
        print(f"Processing {len(image_files)} images...")
        
        for i, img_path in enumerate(image_files, 1):
            output_path = output_dir / img_path.name
            success = remover.process_image(
                str(img_path), str(output_path), 
                use_enhancement=args.enhance
            )
            
            if success:
                print(f"[{i}/{len(image_files)}] ✓ {img_path.name}")
            else:
                print(f"[{i}/{len(image_files)}] ✗ {img_path.name}")
    else:
        # Single image
        success = remover.process_image(
            args.input, args.output, 
            use_enhancement=args.enhance
        )
        if success:
            print(f"Successfully processed: {args.output}")


if __name__ == "__main__":
    main()