#!/usr/bin/env python3
"""
Interactive GUI for Lens Flare Removal with Manual Adjustments
Provides fine-tuning controls for optimal results
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
from pathlib import Path
from typing import Optional, Tuple
import json

from lens_flare_remover import LensFlareRemover
from ai_lens_flare_remover import AILensFlareRemover


class LensFlareEditor:
    """Interactive editor for lens flare removal"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Lens Flare Removal Editor")
        self.root.geometry("1400x800")
        
        # Image data
        self.original_image = None
        self.current_image = None
        self.processed_image = None
        self.image_path = None
        
        # Processing parameters
        self.params = {
            'strength': 0.7,
            'method': 'hybrid',
            'mask_feather': 30,
            'contrast_boost': 1.0,
            'color_correction': 1.0,
            'detail_enhancement': 0.5
        }
        
        # History for undo/redo
        self.history = []
        self.history_index = -1
        
        # Setup UI
        self.setup_ui()
        
        # Bind keyboard shortcuts
        self.setup_shortcuts()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Menu bar
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Image", command=self.open_image, 
                            accelerator="Ctrl+O")
        file_menu.add_command(label="Save Image", command=self.save_image,
                            accelerator="Ctrl+S")
        file_menu.add_command(label="Batch Process", command=self.batch_process)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Undo", command=self.undo,
                            accelerator="Ctrl+Z")
        edit_menu.add_command(label="Redo", command=self.redo,
                            accelerator="Ctrl+Y")
        edit_menu.add_command(label="Reset", command=self.reset_image)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Show Original", command=self.show_original)
        view_menu.add_command(label="Show Processed", command=self.show_processed)
        view_menu.add_command(label="Compare Side-by-Side", command=self.compare_images)
        view_menu.add_command(label="Show Difference Map", command=self.show_difference)
        
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Controls", width=300)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)
        
        self.setup_controls(control_frame)
        
        # Right panel - Image display
        image_frame = ttk.LabelFrame(main_frame, text="Image Preview")
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Image canvas
        self.canvas = tk.Canvas(image_frame, bg='black')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def setup_controls(self, parent):
        """Setup control panel"""
        # Method selection
        ttk.Label(parent, text="Processing Method:").pack(pady=(10, 5))
        self.method_var = tk.StringVar(value="hybrid")
        method_frame = ttk.Frame(parent)
        method_frame.pack(pady=5)
        
        ttk.Radiobutton(method_frame, text="Traditional", 
                       variable=self.method_var, 
                       value="traditional").pack(side=tk.LEFT)
        ttk.Radiobutton(method_frame, text="AI", 
                       variable=self.method_var, 
                       value="ai").pack(side=tk.LEFT)
        ttk.Radiobutton(method_frame, text="Hybrid", 
                       variable=self.method_var, 
                       value="hybrid").pack(side=tk.LEFT)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # Strength slider
        ttk.Label(parent, text="Removal Strength:").pack(pady=(5, 0))
        self.strength_var = tk.DoubleVar(value=0.7)
        self.strength_slider = ttk.Scale(parent, from_=0, to=1, 
                                        variable=self.strength_var,
                                        orient=tk.HORIZONTAL)
        self.strength_slider.pack(fill=tk.X, padx=10)
        self.strength_label = ttk.Label(parent, text="0.70")
        self.strength_label.pack()
        
        # Mask feather slider
        ttk.Label(parent, text="Mask Feathering:").pack(pady=(10, 0))
        self.feather_var = tk.IntVar(value=30)
        self.feather_slider = ttk.Scale(parent, from_=5, to=100,
                                       variable=self.feather_var,
                                       orient=tk.HORIZONTAL)
        self.feather_slider.pack(fill=tk.X, padx=10)
        self.feather_label = ttk.Label(parent, text="30")
        self.feather_label.pack()
        
        # Contrast boost slider
        ttk.Label(parent, text="Contrast Boost:").pack(pady=(10, 0))
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.contrast_slider = ttk.Scale(parent, from_=0.5, to=2.0,
                                        variable=self.contrast_var,
                                        orient=tk.HORIZONTAL)
        self.contrast_slider.pack(fill=tk.X, padx=10)
        self.contrast_label = ttk.Label(parent, text="1.00")
        self.contrast_label.pack()
        
        # Color correction slider
        ttk.Label(parent, text="Color Correction:").pack(pady=(10, 0))
        self.color_var = tk.DoubleVar(value=1.0)
        self.color_slider = ttk.Scale(parent, from_=0, to=2.0,
                                     variable=self.color_var,
                                     orient=tk.HORIZONTAL)
        self.color_slider.pack(fill=tk.X, padx=10)
        self.color_label = ttk.Label(parent, text="1.00")
        self.color_label.pack()
        
        # Detail enhancement slider
        ttk.Label(parent, text="Detail Enhancement:").pack(pady=(10, 0))
        self.detail_var = tk.DoubleVar(value=0.5)
        self.detail_slider = ttk.Scale(parent, from_=0, to=1.0,
                                      variable=self.detail_var,
                                      orient=tk.HORIZONTAL)
        self.detail_slider.pack(fill=tk.X, padx=10)
        self.detail_label = ttk.Label(parent, text="0.50")
        self.detail_label.pack()
        
        # Bind slider updates
        self.strength_var.trace('w', self.update_slider_labels)
        self.feather_var.trace('w', self.update_slider_labels)
        self.contrast_var.trace('w', self.update_slider_labels)
        self.color_var.trace('w', self.update_slider_labels)
        self.detail_var.trace('w', self.update_slider_labels)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # Action buttons
        button_frame = ttk.Frame(parent)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Process", 
                  command=self.process_image).pack(pady=5, fill=tk.X)
        ttk.Button(button_frame, text="Auto Adjust", 
                  command=self.auto_adjust).pack(pady=5, fill=tk.X)
        ttk.Button(button_frame, text="Compare", 
                  command=self.compare_images).pack(pady=5, fill=tk.X)
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_image).pack(pady=5, fill=tk.X)
        
        # Progress bar
        self.progress = ttk.Progressbar(parent, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=(20, 10), padx=10)
    
    def update_slider_labels(self, *args):
        """Update slider value labels"""
        self.strength_label.config(text=f"{self.strength_var.get():.2f}")
        self.feather_label.config(text=f"{self.feather_var.get()}")
        self.contrast_label.config(text=f"{self.contrast_var.get():.2f}")
        self.color_label.config(text=f"{self.color_var.get():.2f}")
        self.detail_label.config(text=f"{self.detail_var.get():.2f}")
    
    def setup_shortcuts(self):
        """Setup keyboard shortcuts"""
        self.root.bind('<Control-o>', lambda e: self.open_image())
        self.root.bind('<Control-s>', lambda e: self.save_image())
        self.root.bind('<Control-z>', lambda e: self.undo())
        self.root.bind('<Control-y>', lambda e: self.redo())
        self.root.bind('<space>', lambda e: self.toggle_view())
        self.root.bind('<Return>', lambda e: self.process_image())
    
    def open_image(self):
        """Open an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                      ("All files", "*.*")]
        )
        
        if file_path:
            self.image_path = file_path
            self.original_image = cv2.imread(file_path)
            self.current_image = self.original_image.copy()
            self.display_image(self.current_image)
            self.status_bar.config(text=f"Loaded: {Path(file_path).name}")
            
            # Clear history
            self.history = [self.current_image.copy()]
            self.history_index = 0
    
    def save_image(self):
        """Save the current image"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "No image to save")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), 
                      ("All files", "*.*")]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.current_image)
            self.status_bar.config(text=f"Saved: {Path(file_path).name}")
            messagebox.showinfo("Success", "Image saved successfully")
    
    def display_image(self, image: np.ndarray, title: str = ""):
        """Display an image on the canvas"""
        if image is None:
            return
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 800
            canvas_height = 600
        
        h, w = image.shape[:2]
        scale = min(canvas_width/w, canvas_height/h, 1.0)
        
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            image_rgb = cv2.resize(image_rgb, (new_w, new_h), 
                                  interpolation=cv2.INTER_AREA)
        
        # Convert to PhotoImage
        image_pil = Image.fromarray(image_rgb)
        self.photo = ImageTk.PhotoImage(image_pil)
        
        # Clear canvas and display
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width//2, canvas_height//2, 
                                image=self.photo, anchor=tk.CENTER)
        
        if title:
            self.canvas.create_text(10, 10, text=title, 
                                   fill="white", anchor=tk.NW,
                                   font=("Arial", 12, "bold"))
    
    def process_image(self):
        """Process the image with current settings"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return
        
        # Start progress
        self.progress.start()
        self.status_bar.config(text="Processing...")
        
        # Process in thread to avoid freezing UI
        thread = threading.Thread(target=self._process_worker)
        thread.start()
    
    def _process_worker(self):
        """Worker thread for image processing"""
        try:
            # Update parameters
            self.params['strength'] = self.strength_var.get()
            self.params['method'] = self.method_var.get()
            self.params['mask_feather'] = self.feather_var.get()
            self.params['contrast_boost'] = self.contrast_var.get()
            self.params['color_correction'] = self.color_var.get()
            self.params['detail_enhancement'] = self.detail_var.get()
            
            # Process based on method
            if self.params['method'] == 'traditional':
                remover = LensFlareRemover(strength=self.params['strength'])
                processed = remover.remove_lens_flare(self.original_image)
            elif self.params['method'] == 'ai':
                remover = AILensFlareRemover()
                processed = remover.remove_flare_ai(self.original_image)
            else:  # hybrid
                trad_remover = LensFlareRemover(strength=self.params['strength'] * 0.7)
                ai_remover = AILensFlareRemover()
                
                trad_result = trad_remover.remove_lens_flare(self.original_image)
                ai_result = ai_remover.remove_flare_ai(self.original_image)
                
                # Blend results
                blend_ratio = 0.5
                processed = cv2.addWeighted(trad_result, 1-blend_ratio,
                                          ai_result, blend_ratio, 0)
            
            # Apply additional adjustments
            processed = self.apply_adjustments(processed)
            
            # Update current image
            self.current_image = processed
            self.processed_image = processed.copy()
            
            # Add to history
            self.add_to_history(processed)
            
            # Update display
            self.root.after(0, self.display_image, processed)
            self.root.after(0, self.progress.stop)
            self.root.after(0, self.status_bar.config, 
                          {'text': 'Processing complete'})
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "Error", str(e))
            self.root.after(0, self.progress.stop)
            self.root.after(0, self.status_bar.config, 
                          {'text': f'Error: {str(e)}'})
    
    def apply_adjustments(self, image: np.ndarray) -> np.ndarray:
        """Apply manual adjustments to processed image"""
        result = image.copy()
        
        # Contrast adjustment
        if self.params['contrast_boost'] != 1.0:
            result = cv2.convertScaleAbs(result, 
                                        alpha=self.params['contrast_boost'],
                                        beta=0)
        
        # Color correction
        if self.params['color_correction'] != 1.0:
            # Adjust saturation
            hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] *= self.params['color_correction']
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # Detail enhancement
        if self.params['detail_enhancement'] > 0:
            # Unsharp masking
            gaussian = cv2.GaussianBlur(result, (0, 0), 2.0)
            enhanced = cv2.addWeighted(result, 
                                      1 + self.params['detail_enhancement'],
                                      gaussian, 
                                      -self.params['detail_enhancement'], 
                                      0)
            result = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return result
    
    def auto_adjust(self):
        """Automatically adjust parameters for optimal results"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return
        
        self.status_bar.config(text="Auto adjusting...")
        
        # Analyze image characteristics
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        
        # Detect overexposure level
        overexposed = np.sum(gray > 250) / gray.size
        
        # Detect contrast
        contrast = np.std(gray) / 128
        
        # Set parameters based on analysis
        if overexposed > 0.1:  # Significant overexposure
            self.strength_var.set(0.9)
            self.method_var.set("ai")
        elif overexposed > 0.05:  # Moderate overexposure
            self.strength_var.set(0.7)
            self.method_var.set("hybrid")
        else:  # Mild overexposure
            self.strength_var.set(0.5)
            self.method_var.set("traditional")
        
        # Adjust contrast based on image
        if contrast < 0.3:
            self.contrast_var.set(1.5)
        elif contrast < 0.5:
            self.contrast_var.set(1.2)
        else:
            self.contrast_var.set(1.0)
        
        self.status_bar.config(text="Auto adjustment complete")
        
        # Process with new settings
        self.process_image()
    
    def compare_images(self):
        """Show side-by-side comparison"""
        if self.original_image is None or self.current_image is None:
            messagebox.showwarning("Warning", "Need both original and processed images")
            return
        
        # Create side-by-side image
        h1, w1 = self.original_image.shape[:2]
        h2, w2 = self.current_image.shape[:2]
        
        h = max(h1, h2)
        combined = np.zeros((h, w1 + w2 + 10, 3), dtype=np.uint8)
        
        # Add images
        combined[:h1, :w1] = self.original_image
        combined[:h2, w1+10:] = self.current_image
        
        # Add separator line
        combined[:, w1:w1+10] = 128
        
        self.display_image(combined, "Original | Processed")
    
    def show_difference(self):
        """Show difference map between original and processed"""
        if self.original_image is None or self.current_image is None:
            messagebox.showwarning("Warning", "Need both original and processed images")
            return
        
        # Calculate difference
        diff = cv2.absdiff(self.original_image, self.current_image)
        
        # Enhance visibility
        diff = cv2.convertScaleAbs(diff, alpha=3.0)
        
        # Create heatmap
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        heatmap = cv2.applyColorMap(gray_diff, cv2.COLORMAP_JET)
        
        self.display_image(heatmap, "Difference Map")
    
    def show_original(self):
        """Show original image"""
        if self.original_image is not None:
            self.display_image(self.original_image, "Original")
    
    def show_processed(self):
        """Show processed image"""
        if self.processed_image is not None:
            self.display_image(self.processed_image, "Processed")
    
    def toggle_view(self):
        """Toggle between original and processed"""
        if self.original_image is None:
            return
        
        # Toggle display
        if hasattr(self, 'showing_original') and self.showing_original:
            self.display_image(self.current_image, "Processed")
            self.showing_original = False
        else:
            self.display_image(self.original_image, "Original")
            self.showing_original = True
    
    def reset_image(self):
        """Reset to original image"""
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.display_image(self.current_image)
            self.add_to_history(self.current_image)
            self.status_bar.config(text="Reset to original")
    
    def add_to_history(self, image: np.ndarray):
        """Add image to history"""
        # Remove any history after current index
        self.history = self.history[:self.history_index + 1]
        
        # Add new image
        self.history.append(image.copy())
        self.history_index += 1
        
        # Limit history size
        max_history = 20
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]
            self.history_index = len(self.history) - 1
    
    def undo(self):
        """Undo last action"""
        if self.history_index > 0:
            self.history_index -= 1
            self.current_image = self.history[self.history_index].copy()
            self.display_image(self.current_image)
            self.status_bar.config(text="Undo")
    
    def redo(self):
        """Redo last undone action"""
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.current_image = self.history[self.history_index].copy()
            self.display_image(self.current_image)
            self.status_bar.config(text="Redo")
    
    def batch_process(self):
        """Open batch processing dialog"""
        BatchDialog(self.root, self.params)


class BatchDialog:
    """Dialog for batch processing configuration"""
    
    def __init__(self, parent, params):
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Batch Processing")
        self.dialog.geometry("500x400")
        
        self.params = params
        self.setup_ui()
    
    def setup_ui(self):
        """Setup batch dialog UI"""
        # Input/output directories
        ttk.Label(self.dialog, text="Input Directory:").grid(row=0, column=0, 
                                                            sticky='w', padx=10, pady=5)
        self.input_entry = ttk.Entry(self.dialog, width=40)
        self.input_entry.grid(row=0, column=1, padx=10, pady=5)
        ttk.Button(self.dialog, text="Browse", 
                  command=self.browse_input).grid(row=0, column=2, padx=5)
        
        ttk.Label(self.dialog, text="Output Directory:").grid(row=1, column=0,
                                                             sticky='w', padx=10, pady=5)
        self.output_entry = ttk.Entry(self.dialog, width=40)
        self.output_entry.grid(row=1, column=1, padx=10, pady=5)
        ttk.Button(self.dialog, text="Browse",
                  command=self.browse_output).grid(row=1, column=2, padx=5)
        
        # Options
        options_frame = ttk.LabelFrame(self.dialog, text="Options")
        options_frame.grid(row=2, column=0, columnspan=3, padx=10, pady=10,
                          sticky='ew')
        
        self.use_current = tk.BooleanVar(value=True)
        ttk.Checkbutton(options_frame, text="Use current settings",
                       variable=self.use_current).pack(anchor='w', padx=10, pady=5)
        
        self.create_backup = tk.BooleanVar(value=True)
        ttk.Checkbutton(options_frame, text="Create backup",
                       variable=self.create_backup).pack(anchor='w', padx=10, pady=5)
        
        self.quality_check = tk.BooleanVar(value=True)
        ttk.Checkbutton(options_frame, text="Enable quality check",
                       variable=self.quality_check).pack(anchor='w', padx=10, pady=5)
        
        # Progress
        self.progress_text = tk.Text(self.dialog, height=10, width=60)
        self.progress_text.grid(row=3, column=0, columnspan=3, padx=10, pady=10)
        
        # Buttons
        button_frame = ttk.Frame(self.dialog)
        button_frame.grid(row=4, column=0, columnspan=3, pady=10)
        
        ttk.Button(button_frame, text="Start", 
                  command=self.start_batch).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Close",
                  command=self.dialog.destroy).pack(side=tk.LEFT, padx=5)
    
    def browse_input(self):
        """Browse for input directory"""
        directory = filedialog.askdirectory(title="Select Input Directory")
        if directory:
            self.input_entry.delete(0, tk.END)
            self.input_entry.insert(0, directory)
    
    def browse_output(self):
        """Browse for output directory"""
        directory = filedialog.askdirectory(title="Select Output Directory")
        if directory:
            self.output_entry.delete(0, tk.END)
            self.output_entry.insert(0, directory)
    
    def start_batch(self):
        """Start batch processing"""
        input_dir = self.input_entry.get()
        output_dir = self.output_entry.get()
        
        if not input_dir or not output_dir:
            messagebox.showwarning("Warning", "Please select input and output directories")
            return
        
        # Log to progress text
        self.progress_text.insert(tk.END, f"Starting batch processing...\n")
        self.progress_text.insert(tk.END, f"Input: {input_dir}\n")
        self.progress_text.insert(tk.END, f"Output: {output_dir}\n")
        self.progress_text.insert(tk.END, "-" * 50 + "\n")
        
        # Import and run batch processor
        from batch_processor import BatchProcessor
        
        # Configure processor
        method = self.params['method'] if self.use_current.get() else 'hybrid'
        
        processor = BatchProcessor(
            method=method,
            quality_check=self.quality_check.get(),
            backup=self.create_backup.get()
        )
        
        # Process in thread
        thread = threading.Thread(
            target=lambda: processor.process_batch(input_dir, output_dir)
        )
        thread.start()
        
        self.progress_text.insert(tk.END, "Processing started in background\n")


def main():
    root = tk.Tk()
    app = LensFlareEditor(root)
    root.mainloop()


if __name__ == "__main__":
    main()