#!/usr/bin/env python3
"""
Advanced Lens Flare Removal Tool
Combines multiple techniques for high-quality lens flare correction
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
from typing import Tuple, Optional
from scipy import ndimage
from scipy.signal import convolve2d
from skimage import restoration, morphology, exposure
from skimage.filters import gaussian
import warnings
warnings.filterwarnings('ignore')


class LensFlareRemover:
    """Advanced lens flare detection and removal"""
    
    def __init__(self, strength: float = 0.7):
        """
        Initialize the lens flare remover
        
        Args:
            strength: Removal strength (0.0-1.0)
        """
        self.strength = strength
        self.debug = False
        
    def detect_flare_regions(self, image: np.ndarray) -> np.ndarray:
        """
        Detect lens flare regions using multiple methods
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Binary mask of flare regions
        """
        # Convert to LAB color space for better luminance isolation
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        
        # Method 1: High luminance detection
        threshold = np.percentile(l_channel, 95)
        bright_mask = l_channel > threshold
        
        # Method 2: Color aberration detection (purple/blue fringing)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Detect purple/blue hues common in lens flares
        lower_purple = np.array([100, 50, 50])
        upper_purple = np.array([150, 255, 255])
        purple_mask = cv2.inRange(hsv, lower_purple, upper_purple)
        
        # Detect overexposed areas
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        
        # Method 3: Gradient-based detection for light streaks
        sobelx = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        gradient_mask = gradient_mag > np.percentile(gradient_mag, 90)
        
        # Combine masks
        combined_mask = bright_mask | (purple_mask > 0) | (white_mask > 0)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask.astype(np.uint8), 
                                        cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        
        # Find connected components and filter small regions
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            combined_mask, connectivity=8)
        
        min_area = image.shape[0] * image.shape[1] * 0.001  # 0.1% of image
        filtered_mask = np.zeros_like(combined_mask)
        
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > min_area:
                filtered_mask[labels == i] = 255
                
        return filtered_mask
    
    def create_smooth_mask(self, binary_mask: np.ndarray, 
                          feather_size: int = 30) -> np.ndarray:
        """
        Create a smooth, feathered mask from binary mask
        
        Args:
            binary_mask: Binary mask
            feather_size: Size of feathering
            
        Returns:
            Smooth mask with values 0-1
        """
        # Distance transform for smooth edges
        dist_transform = cv2.distanceTransform(
            binary_mask, cv2.DIST_L2, 5)
        
        # Normalize and apply sigmoid for smooth transition
        if dist_transform.max() > 0:
            dist_transform = dist_transform / dist_transform.max()
            
        # Apply gaussian blur for feathering
        smooth_mask = cv2.GaussianBlur(dist_transform, 
                                      (feather_size*2+1, feather_size*2+1), 
                                      feather_size/3)
        
        # Apply sigmoid function for smoother transition
        smooth_mask = 1 / (1 + np.exp(-10 * (smooth_mask - 0.5)))
        
        return smooth_mask * self.strength
    
    def inpaint_flare_region(self, image: np.ndarray, 
                            mask: np.ndarray) -> np.ndarray:
        """
        Inpaint the flare region using advanced techniques
        
        Args:
            image: Input image
            mask: Binary mask of regions to inpaint
            
        Returns:
            Inpainted image
        """
        # Method 1: OpenCV inpainting
        inpaint_mask = (mask * 255).astype(np.uint8)
        inpainted_ns = cv2.inpaint(image, inpaint_mask, 7, cv2.INPAINT_NS)
        inpainted_telea = cv2.inpaint(image, inpaint_mask, 7, cv2.INPAINT_TELEA)
        
        # Blend both methods for better results
        inpainted = cv2.addWeighted(inpainted_ns, 0.5, inpainted_telea, 0.5, 0)
        
        return inpainted
    
    def frequency_domain_filtering(self, image: np.ndarray) -> np.ndarray:
        """
        Apply frequency domain filtering to remove periodic patterns
        
        Args:
            image: Input image
            
        Returns:
            Filtered image
        """
        result = np.zeros_like(image)
        
        for i in range(3):  # Process each channel
            channel = image[:, :, i].astype(np.float32)
            
            # Apply FFT
            f_transform = np.fft.fft2(channel)
            f_shift = np.fft.fftshift(f_transform)
            
            # Create notch filter for removing star patterns
            rows, cols = channel.shape
            crow, ccol = rows // 2, cols // 2
            
            # Create mask
            mask = np.ones((rows, cols), np.float32)
            
            # Remove high frequency star patterns
            angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
            for angle in angles:
                for r in range(min(rows, cols)//4, min(rows, cols)//2):
                    x = int(ccol + r * np.cos(angle))
                    y = int(crow + r * np.sin(angle))
                    if 0 <= y < rows and 0 <= x < cols:
                        cv2.circle(mask, (x, y), 3, 0, -1)
            
            # Apply mask
            f_shift_filtered = f_shift * mask
            
            # Inverse FFT
            f_ishift = np.fft.ifftshift(f_shift_filtered)
            filtered = np.fft.ifft2(f_ishift)
            filtered = np.real(filtered)
            
            result[:, :, i] = np.clip(filtered, 0, 255)
            
        return result.astype(np.uint8)
    
    def local_contrast_enhancement(self, image: np.ndarray, 
                                 mask: np.ndarray) -> np.ndarray:
        """
        Enhance local contrast in areas affected by flare
        
        Args:
            image: Input image
            mask: Mask of affected regions
            
        Returns:
            Enhanced image
        """
        # Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Blend based on mask
        smooth_mask = self.create_smooth_mask(mask, feather_size=50)
        l_final = l * (1 - smooth_mask) + l_enhanced * smooth_mask
        
        # Merge and convert back
        lab_enhanced = cv2.merge([l_final.astype(np.uint8), a, b])
        result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        return result
    
    def remove_lens_flare(self, image: np.ndarray) -> np.ndarray:
        """
        Main method to remove lens flare from image
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Processed image with lens flare removed
        """
        # Step 1: Detect flare regions
        flare_mask = self.detect_flare_regions(image)
        
        if np.sum(flare_mask) == 0:
            # No significant flare detected
            return image
        
        # Step 2: Create smooth mask for blending
        smooth_mask = self.create_smooth_mask(flare_mask)
        
        # Step 3: Inpaint the flare regions
        inpainted = self.inpaint_flare_region(image, flare_mask)
        
        # Step 4: Apply frequency domain filtering
        freq_filtered = self.frequency_domain_filtering(image)
        
        # Step 5: Blend all methods
        # Combine inpainted and frequency filtered
        combined = cv2.addWeighted(inpainted, 0.7, freq_filtered, 0.3, 0)
        
        # Blend with original based on smooth mask
        smooth_mask_3ch = np.dstack([smooth_mask] * 3)
        result = image * (1 - smooth_mask_3ch) + combined * smooth_mask_3ch
        result = result.astype(np.uint8)
        
        # Step 6: Local contrast enhancement
        result = self.local_contrast_enhancement(result, flare_mask)
        
        # Step 7: Final color correction
        result = self.color_correction(result, image, smooth_mask)
        
        return result
    
    def color_correction(self, processed: np.ndarray, 
                        original: np.ndarray, 
                        mask: np.ndarray) -> np.ndarray:
        """
        Perform color correction to match original image tones
        
        Args:
            processed: Processed image
            original: Original image
            mask: Mask of processed regions
            
        Returns:
            Color corrected image
        """
        # Calculate color statistics from unaffected regions
        inv_mask = 1 - mask
        inv_mask_3ch = np.dstack([inv_mask] * 3)
        
        # Get mean and std from unaffected regions
        original_masked = original * inv_mask_3ch
        processed_masked = processed * inv_mask_3ch
        
        # Calculate per-channel statistics
        result = np.zeros_like(processed, dtype=np.float32)
        
        for i in range(3):
            orig_chan = original_masked[:, :, i]
            proc_chan = processed[:, :, i].astype(np.float32)
            
            # Get statistics from unaffected areas
            orig_mean = np.mean(orig_chan[inv_mask > 0.5])
            orig_std = np.std(orig_chan[inv_mask > 0.5])
            
            proc_mean = np.mean(proc_chan[inv_mask > 0.5])
            proc_std = np.std(proc_chan[inv_mask > 0.5])
            
            # Normalize and match statistics
            if proc_std > 0:
                proc_chan = (proc_chan - proc_mean) * (orig_std / proc_std) + orig_mean
            
            result[:, :, i] = proc_chan
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def process_image(self, input_path: str, output_path: str) -> bool:
        """
        Process a single image file
        
        Args:
            input_path: Path to input image
            output_path: Path to save processed image
            
        Returns:
            True if successful
        """
        try:
            # Read image
            image = cv2.imread(input_path)
            if image is None:
                print(f"Error: Could not read {input_path}")
                return False
            
            # Process
            result = self.remove_lens_flare(image)
            
            # Save
            cv2.imwrite(output_path, result)
            return True
            
        except Exception as e:
            print(f"Error processing {input_path}: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description='Remove lens flare from images')
    parser.add_argument('input', help='Input image or directory')
    parser.add_argument('output', help='Output image or directory')
    parser.add_argument('--strength', type=float, default=0.7,
                       help='Removal strength (0.0-1.0)')
    parser.add_argument('--batch', action='store_true',
                       help='Process directory of images')
    
    args = parser.parse_args()
    
    # Initialize remover
    remover = LensFlareRemover(strength=args.strength)
    
    if args.batch:
        # Process directory
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process all images
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        for ext in extensions:
            image_files.extend(input_dir.glob(ext))
            image_files.extend(input_dir.glob(ext.upper()))
        
        print(f"Found {len(image_files)} images to process")
        
        for i, img_path in enumerate(image_files, 1):
            output_path = output_dir / img_path.name
            success = remover.process_image(str(img_path), str(output_path))
            
            if success:
                print(f"[{i}/{len(image_files)}] Processed: {img_path.name}")
            else:
                print(f"[{i}/{len(image_files)}] Failed: {img_path.name}")
    else:
        # Process single image
        success = remover.process_image(args.input, args.output)
        if success:
            print(f"Successfully processed: {args.output}")
        else:
            print("Processing failed")


if __name__ == "__main__":
    main()