#!/usr/bin/env python3
"""
Main script for lens flare removal
Provides easy access to all processing methods
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Professional Lens Flare Removal Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single image with traditional method
  python run.py single input.jpg output.jpg --method traditional
  
  # Process with AI method and high strength
  python run.py single input.jpg output.jpg --method ai --strength 0.9
  
  # Batch process 3000 images with hybrid method
  python run.py batch ./input_folder ./output_folder --method hybrid --workers 8
  
  # Open GUI editor for manual adjustments
  python run.py gui
  
  # Quick process with auto settings
  python run.py quick ./event_photos ./processed_photos
        """
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Processing mode')
    
    # Single image processing
    single_parser = subparsers.add_parser('single', 
                                         help='Process a single image')
    single_parser.add_argument('input', help='Input image path')
    single_parser.add_argument('output', help='Output image path')
    single_parser.add_argument('--method', 
                              choices=['traditional', 'ai', 'hybrid'],
                              default='hybrid',
                              help='Processing method (default: hybrid)')
    single_parser.add_argument('--strength', type=float, default=0.7,
                              help='Removal strength 0-1 (default: 0.7)')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch',
                                        help='Process multiple images')
    batch_parser.add_argument('input_dir', help='Input directory')
    batch_parser.add_argument('output_dir', help='Output directory')
    batch_parser.add_argument('--method',
                            choices=['traditional', 'ai', 'hybrid'],
                            default='hybrid',
                            help='Processing method (default: hybrid)')
    batch_parser.add_argument('--workers', type=int,
                            help='Number of parallel workers')
    batch_parser.add_argument('--no-quality-check', action='store_true',
                            help='Disable quality checking')
    batch_parser.add_argument('--no-backup', action='store_true',
                            help='Disable backup of originals')
    batch_parser.add_argument('--resume', action='store_true',
                            help='Resume from previous processing')
    
    # GUI mode
    gui_parser = subparsers.add_parser('gui',
                                      help='Open interactive GUI editor')
    
    # Quick mode for your 3000 images
    quick_parser = subparsers.add_parser('quick',
                                        help='Quick batch process with optimal settings')
    quick_parser.add_argument('input_dir', help='Input directory with event photos')
    quick_parser.add_argument('output_dir', help='Output directory for processed photos')
    
    args = parser.parse_args()
    
    if not args.mode:
        parser.print_help()
        return
    
    if args.mode == 'single':
        # Process single image
        print(f"Processing single image: {args.input}")
        
        if args.method == 'ai':
            from ai_lens_flare_remover import AILensFlareRemover
            remover = AILensFlareRemover()
            success = remover.process_image(args.input, args.output)
        else:
            from lens_flare_remover import LensFlareRemover
            remover = LensFlareRemover(strength=args.strength)
            success = remover.process_image(args.input, args.output)
        
        if success:
            print(f"✓ Successfully processed: {args.output}")
        else:
            print(f"✗ Failed to process image")
            sys.exit(1)
    
    elif args.mode == 'batch':
        # Batch processing
        print(f"Starting batch processing")
        print(f"Input: {args.input_dir}")
        print(f"Output: {args.output_dir}")
        
        from batch_processor import BatchProcessor
        
        processor = BatchProcessor(
            method=args.method,
            num_workers=args.workers,
            quality_check=not args.no_quality_check,
            backup=not args.no_backup
        )
        
        stats = processor.process_batch(
            args.input_dir,
            args.output_dir,
            resume=args.resume
        )
        
        if stats['failed'] > 0:
            sys.exit(1)
    
    elif args.mode == 'gui':
        # Launch GUI
        print("Launching GUI editor...")
        from gui_editor import main as gui_main
        gui_main()
    
    elif args.mode == 'quick':
        # Quick mode with optimal settings for event photos
        print("Quick processing mode for event photos")
        print(f"Input: {args.input_dir}")
        print(f"Output: {args.output_dir}")
        print("Using optimal settings for event photography...")
        
        from batch_processor import BatchProcessor
        import multiprocessing as mp
        
        # Optimal settings for event photos
        processor = BatchProcessor(
            method='hybrid',  # Best quality
            num_workers=min(mp.cpu_count(), 8),  # Efficient processing
            quality_check=True,  # Ensure quality
            backup=True  # Keep originals safe
        )
        
        stats = processor.process_batch(
            args.input_dir,
            args.output_dir,
            resume=True  # Allow resuming if interrupted
        )
        
        print("\n" + "="*60)
        print("QUICK PROCESSING COMPLETE")
        print(f"Successfully processed: {stats['processed']}/{stats['total']} images")
        print(f"Check {args.output_dir} for results")
        print(f"Originals backed up in {args.output_dir}/originals")
        print("="*60)
        
        if stats['failed'] > 0:
            print(f"\n⚠ Warning: {stats['failed']} images failed to process")
            print("Check batch_processing.log for details")


if __name__ == "__main__":
    main()