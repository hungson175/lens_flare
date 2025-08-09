# Quick Start Guide - Process 3000 Event Photos

## Fastest Setup with uv (5 minutes)

### Step 1: One-Command Setup
```bash
# This installs everything you need
./setup_uv.sh
```

### Step 2: Choose Your Processing Mode

#### Option A: Quick Processing (Balanced Speed/Quality)
```bash
# Good for most cases - processes in 3-4 hours
./run_with_uv.sh quick /path/to/event/photos /path/to/output
```

#### Option B: Best Quality (Recommended for Professional Results)
```bash
# Highest quality with full checking - processes in 4-5 hours
uv run python run.py batch /path/to/your/event/photos /path/to/output \
  --method hybrid \
  --workers 4 \
  --resume
```

#### Option C: Maximum Quality (Slower but Best Results)
```bash
# Pure AI processing for maximum quality - processes in 6-8 hours
uv run python run.py batch /path/to/your/event/photos /path/to/output \
  --method ai \
  --workers 2
```

The tool will:
- ✅ Process all 3000 images automatically
- ✅ Use AI for severe flares, traditional for mild ones  
- ✅ Create backups of your originals
- ✅ Show progress in real-time
- ✅ Allow resuming if interrupted

## Alternative: Using Make Commands

```bash
# Install with uv
make install

# Process your photos
make quick-process INPUT=/path/to/photos OUTPUT=/path/to/output
```

## Processing a Single Problem Image

If you have a particularly difficult image:

```bash
# Open GUI for manual adjustments
./run_with_uv.sh gui

# Or process single file
./run_with_uv.sh single problem_photo.jpg fixed_photo.jpg
```

## Expected Timeline

For 3000 images (assuming 4-8 megapixel photos):
- **Setup time**: 2-3 minutes
- **Processing time**: 3-4 hours
- **Per image**: ~4 seconds average

## Tips for Best Results

1. **Free up disk space**: You'll need ~2x your photo folder size
   - Original photos: X GB
   - Processed photos: X GB  
   - Backups: X GB (optional but recommended)

2. **Close other programs** to maximize processing speed

3. **Use SSD if possible** for faster read/write

4. **Check first few results** after 5 minutes to ensure quality meets expectations

## Monitoring Progress

The tool shows:
```
Processing images: 100%|████████████| 3000/3000 [3:45:22<00:00, 4.51s/img]
Processed: 2998, Failed: 2
```

## Results Location

```
output_folder/
├── *.jpg                      # Your processed photos
├── originals/                 # Backup of originals (safe!)
├── processing_report.json     # Detailed statistics
└── batch_processing.log       # Error details if any
```

## Troubleshooting

**"Command not found"**
```bash
# Make scripts executable
chmod +x setup_uv.sh run_with_uv.sh
```

**"Out of memory"**
```bash
# Use fewer workers
uv run python run.py batch input output --workers 2
```

**"Some images failed"**
Check `batch_processing.log` and use GUI mode for problem images:
```bash
./run_with_uv.sh gui
```

## Need Help?

1. Check processing_report.json for statistics
2. Review batch_processing.log for errors
3. Use GUI mode for manual corrections
4. Adjust strength parameter if needed

## Success Metrics

After processing, you should see:
- ✨ 90%+ reduction in lens flare artifacts
- 🎨 Preserved natural colors
- 📸 Maintained image sharpness
- 👥 Clear faces and subjects