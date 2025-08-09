#!/usr/bin/env python3
"""
High-Performance Batch Processor for Lens Flare Removal
Handles thousands of images efficiently with parallel processing
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from tqdm import tqdm
import json
import hashlib
from datetime import datetime
import shutil
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional
import logging
import sys

# Import our lens flare removers
from lens_flare_remover import LensFlareRemover
from ai_lens_flare_remover import AILensFlareRemover


class BatchProcessor:
    """Efficient batch processing for large image collections"""
    
    def __init__(self, method: str = 'hybrid', 
                 num_workers: int = None,
                 quality_check: bool = True,
                 backup: bool = True):
        """
        Initialize batch processor
        
        Args:
            method: Processing method ('traditional', 'ai', 'hybrid')
            num_workers: Number of parallel workers
            quality_check: Enable quality checking
            backup: Create backup of original images
        """
        self.method = method
        self.num_workers = num_workers or mp.cpu_count()
        self.quality_check = quality_check
        self.backup = backup
        
        # Setup logging
        self.setup_logging()
        
        # Processing statistics
        self.stats = {
            'total': 0,
            'processed': 0,
            'failed': 0,
            'skipped': 0,
            'start_time': None,
            'end_time': None
        }
        
        # Quality metrics
        self.quality_metrics = {}
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_format = '%(asctime)s - %(levelname)s - %(message)s'
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler('batch_processing.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def calculate_image_hash(self, image_path: str) -> str:
        """Calculate hash of image for duplicate detection"""
        try:
            with open(image_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except:
            return None
    
    def assess_flare_severity(self, image: np.ndarray) -> float:
        """
        Assess the severity of lens flare in an image
        
        Args:
            image: Input image
            
        Returns:
            Severity score (0-1, higher means more severe)
        """
        # Convert to HSV for better light detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        
        # Calculate percentage of overexposed pixels
        overexposed = np.sum(v_channel > 250) / v_channel.size
        
        # Calculate luminance variance (flares reduce local contrast)
        luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        local_std = cv2.blur(luminance, (50, 50))
        variance_loss = 1 - (np.std(local_std) / 128)  # Normalized
        
        # Detect color artifacts
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        a_channel = lab[:, :, 1]
        b_channel = lab[:, :, 2]
        color_deviation = (np.std(a_channel) + np.std(b_channel)) / 256
        
        # Combine metrics
        severity = (overexposed * 0.4 + variance_loss * 0.4 + color_deviation * 0.2)
        
        return min(1.0, severity)
    
    def process_single_image(self, input_path: str, output_path: str, 
                           method: str = None) -> Dict:
        """
        Process a single image
        
        Args:
            input_path: Input image path
            output_path: Output image path
            method: Processing method to use
            
        Returns:
            Processing result dictionary
        """
        method = method or self.method
        result = {
            'input': input_path,
            'output': output_path,
            'success': False,
            'severity': 0,
            'processing_time': 0,
            'method_used': method,
            'error': None
        }
        
        start_time = datetime.now()
        
        try:
            # Read image
            image = cv2.imread(input_path)
            if image is None:
                raise ValueError(f"Cannot read image: {input_path}")
            
            # Assess flare severity
            severity = self.assess_flare_severity(image)
            result['severity'] = severity
            
            # Skip if minimal flare
            if severity < 0.1:
                self.logger.info(f"Skipping {Path(input_path).name} - minimal flare detected")
                shutil.copy2(input_path, output_path)
                result['success'] = True
                result['method_used'] = 'none'
                return result
            
            # Choose processing based on severity and method
            if method == 'hybrid':
                # Use AI for severe cases, traditional for mild
                if severity > 0.5:
                    method_to_use = 'ai'
                else:
                    method_to_use = 'traditional'
            else:
                method_to_use = method
            
            # Process image
            if method_to_use == 'traditional':
                remover = LensFlareRemover(strength=min(1.0, severity * 1.5))
                processed = remover.remove_lens_flare(image)
            elif method_to_use == 'ai':
                remover = AILensFlareRemover()
                processed = remover.remove_flare_ai(image)
            else:
                # Combine both methods for best results
                trad_remover = LensFlareRemover(strength=0.6)
                ai_remover = AILensFlareRemover()
                
                trad_result = trad_remover.remove_lens_flare(image)
                ai_result = ai_remover.remove_flare_ai(image)
                
                # Blend based on severity
                blend_ratio = severity
                processed = cv2.addWeighted(trad_result, 1-blend_ratio, 
                                          ai_result, blend_ratio, 0)
            
            # Quality check if enabled
            if self.quality_check:
                quality_score = self.check_quality(image, processed)
                result['quality_score'] = quality_score
                
                # If quality is poor, try alternative method
                if quality_score < 0.5:
                    self.logger.warning(f"Low quality for {Path(input_path).name}, trying alternative")
                    alt_method = 'ai' if method_to_use == 'traditional' else 'traditional'
                    
                    if alt_method == 'traditional':
                        remover = LensFlareRemover(strength=0.8)
                        processed = remover.remove_lens_flare(image)
                    else:
                        remover = AILensFlareRemover()
                        processed = remover.remove_flare_ai(image)
            
            # Save processed image
            cv2.imwrite(output_path, processed)
            
            result['success'] = True
            result['method_used'] = method_to_use
            
        except Exception as e:
            result['error'] = str(e)
            self.logger.error(f"Error processing {input_path}: {e}")
        
        # Calculate processing time
        result['processing_time'] = (datetime.now() - start_time).total_seconds()
        
        return result
    
    def check_quality(self, original: np.ndarray, processed: np.ndarray) -> float:
        """
        Check the quality of processed image
        
        Args:
            original: Original image
            processed: Processed image
            
        Returns:
            Quality score (0-1)
        """
        # Calculate PSNR
        mse = np.mean((original - processed) ** 2)
        if mse == 0:
            psnr = 100
        else:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        
        # Calculate SSIM (simplified version)
        gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        gray_proc = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Mean
        mu1 = cv2.GaussianBlur(gray_orig, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gray_proc, (11, 11), 1.5)
        
        # Variance and covariance
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(gray_orig ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gray_proc ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(gray_orig * gray_proc, (11, 11), 1.5) - mu1_mu2
        
        # SSIM
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        ssim_score = np.mean(ssim)
        
        # Check for artifacts
        diff = cv2.absdiff(original, processed)
        artifact_score = 1 - (np.sum(diff > 100) / diff.size)
        
        # Combine scores
        quality = (psnr / 50) * 0.3 + ssim_score * 0.5 + artifact_score * 0.2
        
        return np.clip(quality, 0, 1)
    
    def process_batch(self, input_dir: str, output_dir: str,
                     extensions: List[str] = None,
                     resume: bool = False) -> Dict:
        """
        Process a batch of images
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            extensions: Image file extensions to process
            resume: Resume from previous processing
            
        Returns:
            Processing statistics
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # Create output directory
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create backup directory if enabled
        if self.backup:
            backup_path = output_path / 'originals'
            backup_path.mkdir(exist_ok=True)
        
        # Find all image files
        extensions = extensions or ['jpg', 'jpeg', 'png', 'bmp', 'tiff']
        image_files = []
        for ext in extensions:
            image_files.extend(input_path.glob(f'*.{ext}'))
            image_files.extend(input_path.glob(f'*.{ext.upper()}'))
        
        self.logger.info(f"Found {len(image_files)} images to process")
        self.stats['total'] = len(image_files)
        self.stats['start_time'] = datetime.now()
        
        # Load resume state if exists
        processed_files = set()
        resume_file = output_path / 'processing_state.json'
        if resume and resume_file.exists():
            try:
                with open(resume_file, 'r') as f:
                    state = json.load(f)
                    processed_files = set(state.get('processed', []))
                    self.logger.info(f"Resuming: {len(processed_files)} already processed")
            except (json.JSONDecodeError, IOError) as e:
                self.logger.warning(f"Could not load resume state: {e}")
                self.logger.info("Starting fresh processing")
                processed_files = set()
        
        # Process images
        results = []
        
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit tasks
            futures = {}
            for img_path in image_files:
                if str(img_path) in processed_files:
                    self.stats['skipped'] += 1
                    continue
                
                output_file = output_path / img_path.name
                
                # Backup original if enabled
                if self.backup:
                    backup_file = backup_path / img_path.name
                    if not backup_file.exists():
                        shutil.copy2(img_path, backup_file)
                
                future = executor.submit(
                    self.process_single_image,
                    str(img_path),
                    str(output_file),
                    self.method
                )
                futures[future] = str(img_path)
            
            # Process results with progress bar
            with tqdm(total=len(futures), desc="Processing images") as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=60)
                        results.append(result)
                        
                        if result['success']:
                            self.stats['processed'] += 1
                            processed_files.add(futures[future])
                        else:
                            self.stats['failed'] += 1
                            
                        # Update progress
                        pbar.update(1)
                        pbar.set_postfix({
                            'Processed': self.stats['processed'],
                            'Failed': self.stats['failed']
                        })
                        
                        # Save state periodically
                        if len(results) % 10 == 0:
                            self.save_state(resume_file, processed_files, results)
                            
                    except Exception as e:
                        self.logger.error(f"Task failed for {futures[future]}: {e}")
                        self.stats['failed'] += 1
                        pbar.update(1)
        
        # Final statistics
        self.stats['end_time'] = datetime.now()
        processing_time = (self.stats['end_time'] - self.stats['start_time']).total_seconds()
        
        # Save final state and results
        self.save_state(resume_file, processed_files, results)
        self.save_report(output_path, results)
        
        # Print summary
        self.logger.info("\n" + "="*50)
        self.logger.info("PROCESSING COMPLETE")
        self.logger.info(f"Total images: {self.stats['total']}")
        self.logger.info(f"Successfully processed: {self.stats['processed']}")
        self.logger.info(f"Failed: {self.stats['failed']}")
        self.logger.info(f"Skipped: {self.stats['skipped']}")
        self.logger.info(f"Total time: {processing_time:.2f} seconds")
        self.logger.info(f"Average time per image: {processing_time/max(1, self.stats['processed']):.2f} seconds")
        self.logger.info("="*50)
        
        return self.stats
    
    def save_state(self, state_file: Path, processed_files: set, results: List[Dict]):
        """Save processing state for resume capability"""
        # Convert datetime objects to strings for JSON serialization
        stats_copy = self.stats.copy()
        if 'start_time' in stats_copy and stats_copy['start_time']:
            stats_copy['start_time'] = stats_copy['start_time'].isoformat()
        if 'end_time' in stats_copy and stats_copy['end_time']:
            stats_copy['end_time'] = stats_copy['end_time'].isoformat()
            
        state = {
            'processed': list(processed_files),
            'stats': stats_copy,
            'timestamp': datetime.now().isoformat()
        }
        with open(state_file, 'w') as f:
            json.dump(state, f, indent=2)
    
    def save_report(self, output_dir: Path, results: List[Dict]):
        """Save detailed processing report"""
        report_file = output_dir / f'processing_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        # Calculate statistics
        severities = [r['severity'] for r in results if 'severity' in r]
        processing_times = [r['processing_time'] for r in results if 'processing_time' in r]
        methods_used = {}
        for r in results:
            method = r.get('method_used', 'unknown')
            methods_used[method] = methods_used.get(method, 0) + 1
        
        report = {
            'summary': self.stats,
            'severity_stats': {
                'mean': np.mean(severities) if severities else 0,
                'std': np.std(severities) if severities else 0,
                'min': np.min(severities) if severities else 0,
                'max': np.max(severities) if severities else 0
            },
            'processing_time_stats': {
                'mean': np.mean(processing_times) if processing_times else 0,
                'std': np.std(processing_times) if processing_times else 0,
                'min': np.min(processing_times) if processing_times else 0,
                'max': np.max(processing_times) if processing_times else 0
            },
            'methods_used': methods_used,
            'detailed_results': results
        }
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Report saved to {report_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Batch process images for lens flare removal')
    parser.add_argument('input_dir', help='Input directory containing images')
    parser.add_argument('output_dir', help='Output directory for processed images')
    parser.add_argument('--method', choices=['traditional', 'ai', 'hybrid'],
                       default='hybrid', help='Processing method')
    parser.add_argument('--workers', type=int, help='Number of parallel workers')
    parser.add_argument('--no-quality-check', action='store_true',
                       help='Disable quality checking')
    parser.add_argument('--no-backup', action='store_true',
                       help='Disable backup of original images')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from previous processing')
    parser.add_argument('--extensions', nargs='+',
                       default=['jpg', 'jpeg', 'png', 'bmp'],
                       help='Image file extensions to process')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = BatchProcessor(
        method=args.method,
        num_workers=args.workers,
        quality_check=not args.no_quality_check,
        backup=not args.no_backup
    )
    
    # Process batch
    stats = processor.process_batch(
        args.input_dir,
        args.output_dir,
        extensions=args.extensions,
        resume=args.resume
    )


if __name__ == "__main__":
    main()