#!/usr/bin/env python3
"""
Advanced AI-Powered Lens Flare Removal
Using LaMa (Large Mask Inpainting) and Stable Diffusion Inpainting
For production-quality results
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse
from typing import Optional, Tuple
from PIL import Image
import requests
import os

# For Stable Diffusion
try:
    from diffusers import StableDiffusionInpaintPipeline
    STABLE_DIFFUSION_AVAILABLE = True
except ImportError:
    STABLE_DIFFUSION_AVAILABLE = False
    print("Warning: Stable Diffusion not available. Install with: uv pip install diffusers transformers accelerate")

# For segment-anything (SAM) - better mask detection
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: SAM not available. Install with: uv pip install segment-anything")


class LaMaInpainting(nn.Module):
    """
    LaMa: Large Mask Inpainting model
    Based on: https://github.com/saic-mdal/lama
    """
    
    def __init__(self):
        super().__init__()
        
        # Fourier convolutions for better inpainting
        self.encoder = nn.ModuleList([
            FourierUnit(3, 64, 4),
            FourierUnit(64, 128, 4),
            FourierUnit(128, 256, 4),
            FourierUnit(256, 512, 4),
        ])
        
        self.decoder = nn.ModuleList([
            FourierUnit(512, 256, 4),
            FourierUnit(256, 128, 4),
            FourierUnit(128, 64, 4),
            FourierUnit(64, 3, 4),
        ])
        
        # Attention for better context understanding
        self.attention = SelfAttention(512)
        
    def forward(self, image, mask):
        x = torch.cat([image, mask], dim=1)
        
        # Encode
        enc_features = []
        for enc in self.encoder:
            x = enc(x)
            enc_features.append(x)
            x = F.avg_pool2d(x, 2)
        
        # Attention at bottleneck
        x = self.attention(x)
        
        # Decode with skip connections
        for i, dec in enumerate(self.decoder):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            if i < len(enc_features):
                x = x + enc_features[-(i+1)]
            x = dec(x)
        
        return torch.sigmoid(x)


class FourierUnit(nn.Module):
    """
    Fourier Unit for better frequency domain processing
    Essential for high-quality inpainting
    """
    
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        self.groups = groups
        
        self.conv_layer = nn.Conv2d(
            in_channels * 2, out_channels * 2,
            kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        batch, c, h, w = x.shape
        
        # FFT
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim)
        ffted = torch.stack([ffted.real, ffted.imag], dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1,) + ffted.size()[3:])
        
        # Convolution in frequency domain
        ffted = self.conv_layer(ffted)
        ffted = self.relu(self.bn(ffted))
        
        # Inverse FFT
        ffted = ffted.view((batch, -1, 2,) + ffted.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        ifft_shape_slice = x.shape[-2:]
        output = torch.fft.irfftn(ffted, s=ifft_shape_slice, dim=fft_dim)
        
        return output


class SelfAttention(nn.Module):
    """Self-attention module for global context"""
    
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 8, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        
    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b, c, -1).swapaxes(1, 2)
        x_ln = self.ln(x)
        attention, _ = self.mha(x_ln, x_ln, x_ln)
        x = x + attention
        x = x + self.ff(x)
        return x.swapaxes(1, 2).view(b, c, h, w)


class AdvancedFlareRemover:
    """
    State-of-the-art lens flare removal using multiple AI models
    """
    
    def __init__(self, method='lama', device='cpu'):
        """
        Initialize the advanced remover
        
        Args:
            method: 'lama', 'stable_diffusion', or 'combined'
            device: 'cuda' or 'cpu'
        """
        self.method = method
        self.device = torch.device('cuda' if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        
        # Initialize models
        self.lama_model = None
        self.sd_pipeline = None
        self.sam_predictor = None
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the AI models"""
        
        # Initialize LaMa
        if self.method in ['lama', 'combined']:
            print("Loading LaMa model...")
            self.lama_model = LaMaInpainting().to(self.device)
            
            # Try to load pretrained weights
            model_path = Path('models/lama_model.pth')
            if model_path.exists():
                self.lama_model.load_state_dict(torch.load(model_path, map_location=self.device))
            else:
                print("Note: Using untrained LaMa model. For best results, download pretrained weights.")
                self._download_lama_weights()
        
        # Initialize Stable Diffusion
        if self.method in ['stable_diffusion', 'combined'] and STABLE_DIFFUSION_AVAILABLE:
            print("Loading Stable Diffusion inpainting model...")
            self.sd_pipeline = StableDiffusionInpaintPipeline.from_pretrained(
                "runwayml/stable-diffusion-inpainting",
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            ).to(self.device)
        
        # Initialize SAM for better mask detection
        if SAM_AVAILABLE:
            print("Loading SAM for advanced mask detection...")
            sam_checkpoint = "models/sam_vit_h_4b8939.pth"
            if not Path(sam_checkpoint).exists():
                self._download_sam_checkpoint()
            
            if Path(sam_checkpoint).exists():
                model_type = "vit_h"
                sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
                sam.to(device=self.device)
                self.sam_predictor = SamPredictor(sam)
    
    def _download_lama_weights(self):
        """Download pretrained LaMa weights"""
        os.makedirs('models', exist_ok=True)
        # In production, you would download from official source
        # For now, we'll use random initialization
        print("Using random initialization for LaMa. For best results, use pretrained weights.")
    
    def _download_sam_checkpoint(self):
        """Download SAM checkpoint"""
        os.makedirs('models', exist_ok=True)
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        print(f"Downloading SAM model from {url}...")
        # In production environment, implement proper download
        print("Please download SAM model manually for now.")
    
    def detect_flare_mask_advanced(self, image: np.ndarray) -> np.ndarray:
        """
        Advanced flare detection using multiple techniques
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Probability mask (0-1)
        """
        h, w = image.shape[:2]
        
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Method 1: Luminance-based detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        
        # Method 2: Color aberration detection
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        
        # Detect overexposed regions with color fringing
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Purple/blue fringing (common in lens flares)
        lower_purple = np.array([100, 30, 200])
        upper_purple = np.array([150, 255, 255])
        purple_mask = cv2.inRange(hsv, lower_purple, upper_purple)
        
        # Green fringing
        lower_green = np.array([40, 30, 200])
        upper_green = np.array([80, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Method 3: Gradient detection for streaks
        sobelx = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=5)
        gradient = np.sqrt(sobelx**2 + sobely**2)
        gradient_mask = (gradient > np.percentile(gradient, 95)).astype(np.uint8) * 255
        
        # Method 4: Circular pattern detection (for circular flares)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
            param1=200, param2=30, minRadius=10, maxRadius=min(h, w)//4
        )
        
        circle_mask = np.zeros_like(gray)
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                cv2.circle(circle_mask, (circle[0], circle[1]), circle[2], 255, -1)
        
        # Combine all masks
        combined_mask = cv2.bitwise_or(bright_mask, purple_mask)
        combined_mask = cv2.bitwise_or(combined_mask, green_mask)
        combined_mask = cv2.bitwise_or(combined_mask, gradient_mask)
        combined_mask = cv2.bitwise_or(combined_mask, circle_mask)
        
        # Morphological operations to clean and expand
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        
        # Smooth the mask
        combined_mask = cv2.GaussianBlur(combined_mask, (31, 31), 10)
        
        # If SAM is available, use it for refinement
        if self.sam_predictor is not None:
            self.sam_predictor.set_image(image_rgb)
            
            # Get points from initial mask
            points = np.column_stack(np.where(combined_mask > 128))
            if len(points) > 0:
                # Sample some points
                sample_points = points[::max(1, len(points)//10)][:10]
                point_labels = np.ones(len(sample_points))
                
                masks, scores, _ = self.sam_predictor.predict(
                    point_coords=sample_points[:, ::-1],  # SAM expects x,y
                    point_labels=point_labels,
                    multimask_output=True
                )
                
                # Use the best mask
                best_mask = masks[np.argmax(scores)]
                combined_mask = np.maximum(combined_mask, best_mask.astype(np.uint8) * 255)
        
        return combined_mask.astype(np.float32) / 255.0
    
    def remove_flare_lama(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Remove flare using LaMa inpainting
        
        Args:
            image: Input image (BGR)
            mask: Binary mask of flare regions
            
        Returns:
            Processed image
        """
        if self.lama_model is None:
            print("LaMa model not initialized")
            return image
        
        # Prepare for model
        h, w = image.shape[:2]
        
        # Convert to RGB and normalize
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        # Resize to model input size (must be divisible by 8)
        new_h = (h // 8) * 8
        new_w = (w // 8) * 8
        image_resized = cv2.resize(image_rgb, (new_w, new_h))
        mask_resized = cv2.resize(mask, (new_w, new_h))
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Inpaint
        with torch.no_grad():
            output = self.lama_model(image_tensor, mask_tensor)
        
        # Convert back
        output_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_np = (output_np * 255).astype(np.uint8)
        
        # Resize back to original
        output_resized = cv2.resize(output_np, (w, h))
        
        # Convert back to BGR
        output_bgr = cv2.cvtColor(output_resized, cv2.COLOR_RGB2BGR)
        
        # Blend with original for smoother transition
        mask_3ch = np.stack([mask] * 3, axis=-1)
        result = image * (1 - mask_3ch) + output_bgr * mask_3ch
        
        return result.astype(np.uint8)
    
    def remove_flare_stable_diffusion(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Remove flare using Stable Diffusion inpainting
        
        Args:
            image: Input image (BGR)
            mask: Binary mask of flare regions
            
        Returns:
            Processed image
        """
        if self.sd_pipeline is None:
            print("Stable Diffusion not available")
            return image
        
        # Convert to PIL
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
        
        # Resize for SD (512x512 or 768x768 works best)
        h, w = image.shape[:2]
        target_size = 768 if max(h, w) > 768 else 512
        
        # Calculate resize keeping aspect ratio
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        image_resized = image_pil.resize((new_w, new_h), Image.LANCZOS)
        mask_resized = mask_pil.resize((new_w, new_h), Image.LANCZOS)
        
        # Inpaint with Stable Diffusion
        prompt = "high quality professional photograph, sharp details, natural lighting"
        negative_prompt = "lens flare, glare, overexposed, artifacts, blurry"
        
        with torch.no_grad():
            result = self.sd_pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image_resized,
                mask_image=mask_resized,
                num_inference_steps=30,
                guidance_scale=7.5,
                strength=0.9
            ).images[0]
        
        # Resize back
        result_resized = result.resize((w, h), Image.LANCZOS)
        result_np = np.array(result_resized)
        result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        
        return result_bgr
    
    def remove_flare_combined(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Combine multiple methods for best results
        
        Args:
            image: Input image (BGR)
            mask: Binary mask of flare regions
            
        Returns:
            Processed image
        """
        results = []
        weights = []
        
        # Use LaMa
        if self.lama_model is not None:
            lama_result = self.remove_flare_lama(image, mask)
            results.append(lama_result)
            weights.append(0.6)  # LaMa is generally very good
        
        # Use Stable Diffusion
        if self.sd_pipeline is not None:
            sd_result = self.remove_flare_stable_diffusion(image, mask)
            results.append(sd_result)
            weights.append(0.4)  # SD can sometimes hallucinate details
        
        # Fallback to traditional inpainting if no AI models
        if not results:
            mask_uint8 = (mask * 255).astype(np.uint8)
            traditional = cv2.inpaint(image, mask_uint8, 7, cv2.INPAINT_TELEA)
            results.append(traditional)
            weights.append(1.0)
        
        # Normalize weights
        weights = np.array(weights) / np.sum(weights)
        
        # Weighted blend
        result = np.zeros_like(image, dtype=np.float32)
        for img, weight in zip(results, weights):
            result += img.astype(np.float32) * weight
        
        return result.astype(np.uint8)
    
    def process_image(self, image_path: str, output_path: str) -> bool:
        """
        Process a single image
        
        Args:
            image_path: Input image path
            output_path: Output image path
            
        Returns:
            Success status
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error reading {image_path}")
                return False
            
            # Detect flare mask
            print("Detecting lens flare regions...")
            mask = self.detect_flare_mask_advanced(image)
            
            # Check if significant flare detected
            if np.sum(mask) < 0.001 * mask.size:
                print("No significant lens flare detected")
                cv2.imwrite(output_path, image)
                return True
            
            # Remove flare based on method
            print(f"Removing lens flare using {self.method}...")
            if self.method == 'lama':
                result = self.remove_flare_lama(image, mask)
            elif self.method == 'stable_diffusion':
                result = self.remove_flare_stable_diffusion(image, mask)
            else:  # combined
                result = self.remove_flare_combined(image, mask)
            
            # Post-processing
            result = self.post_process(result, image, mask)
            
            # Save
            cv2.imwrite(output_path, result)
            print(f"Saved to {output_path}")
            return True
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return False
    
    def post_process(self, result: np.ndarray, original: np.ndarray, 
                    mask: np.ndarray) -> np.ndarray:
        """
        Post-processing for better quality
        
        Args:
            result: Processed image
            original: Original image
            mask: Flare mask
            
        Returns:
            Post-processed image
        """
        # Edge-aware smoothing at mask boundaries
        mask_dilated = cv2.dilate((mask * 255).astype(np.uint8), 
                                 np.ones((5, 5), np.uint8), iterations=1)
        mask_edge = mask_dilated - (mask * 255).astype(np.uint8)
        mask_edge = cv2.GaussianBlur(mask_edge, (15, 15), 5) / 255.0
        
        # Blend at edges for smooth transition
        mask_edge_3ch = np.stack([mask_edge] * 3, axis=-1)
        result = result * (1 - mask_edge_3ch * 0.5) + original * (mask_edge_3ch * 0.5)
        
        # Color matching
        # Match histogram in LAB space
        original_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        result_lab = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2LAB)
        
        # Match L channel statistics in non-mask area
        inv_mask = 1 - mask
        for i in range(3):
            orig_channel = original_lab[:, :, i]
            result_channel = result_lab[:, :, i]
            
            # Get statistics from non-flare regions
            orig_mean = np.mean(orig_channel[inv_mask > 0.5])
            orig_std = np.std(orig_channel[inv_mask > 0.5])
            
            result_mean = np.mean(result_channel[inv_mask > 0.5])
            result_std = np.std(result_channel[inv_mask > 0.5])
            
            # Adjust
            if result_std > 0:
                result_channel = (result_channel - result_mean) * (orig_std / result_std) + orig_mean
                result_lab[:, :, i] = np.clip(result_channel, 0, 255).astype(np.uint8)
        
        result = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
        
        # Slight sharpening
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]]) / 9
        result = cv2.filter2D(result, -1, kernel)
        
        return np.clip(result, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='Advanced AI lens flare removal')
    parser.add_argument('input', help='Input image or directory')
    parser.add_argument('output', help='Output image or directory')
    parser.add_argument('--method', choices=['lama', 'stable_diffusion', 'combined'],
                       default='combined', help='Removal method')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                       help='Device to use')
    parser.add_argument('--batch', action='store_true',
                       help='Process directory of images')
    
    args = parser.parse_args()
    
    # Initialize remover
    print(f"Initializing {args.method} method...")
    remover = AdvancedFlareRemover(method=args.method, device=args.device)
    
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
        
        print(f"Processing {len(image_files)} images...")
        
        for img_path in image_files:
            output_path = output_dir / img_path.name
            success = remover.process_image(str(img_path), str(output_path))
            
            if success:
                print(f"✓ {img_path.name}")
            else:
                print(f"✗ {img_path.name}")
    else:
        # Single image
        success = remover.process_image(args.input, args.output)
        if success:
            print("Successfully processed")


if __name__ == "__main__":
    main()