# Quality Settings Guide

## Choosing the Right Processing Mode for Your Photos

### Quick Decision Tree

```
Is this for professional/client work?
├─ YES → Use Maximum Quality (AI mode)
└─ NO → Is time critical?
    ├─ YES → Use Quick mode
    └─ NO → Use Best Quality (Hybrid mode) ← RECOMMENDED
```

## Detailed Command Reference

### 🏆 Maximum Quality (Professional/Portfolio)
```bash
# Full AI processing with quality checks
uv run python run.py batch /path/to/photos /path/to/output \
  --method ai \
  --workers 2
```
- **Processing time**: 6-8 seconds per image
- **Quality score**: 95-99%
- **Use when**: Client deliverables, portfolio, exhibitions
- **Pros**: Best flare removal, handles complex artifacts
- **Cons**: Slowest processing, high CPU/GPU usage

### ⭐ Best Quality (Recommended)
```bash
# Intelligent hybrid processing
uv run python run.py batch /path/to/photos /path/to/output \
  --method hybrid \
  --workers 4 \
  --resume
```
- **Processing time**: 4-5 seconds per image
- **Quality score**: 85-95%
- **Use when**: Event photography, general professional work
- **Pros**: Smart selection, quality checking, resumable
- **Cons**: Slightly slower than quick mode

### 🚀 Quick Mode (Time-Sensitive)
```bash
# Fast processing with good results
./run_with_uv.sh quick /path/to/photos /path/to/output
```
- **Processing time**: 3-4 seconds per image
- **Quality score**: 75-85%
- **Use when**: Large batches, preview generation, time constraints
- **Pros**: Fastest option, still good quality
- **Cons**: May miss subtle flares

## Advanced Quality Settings

### Custom Strength Settings
```bash
# For heavy flares (concerts, stage lighting)
uv run python run.py single input.jpg output.jpg \
  --method hybrid \
  --strength 0.9

# For subtle flares (outdoor events)
uv run python run.py single input.jpg output.jpg \
  --method traditional \
  --strength 0.5
```

### GPU Acceleration (2-3x Faster)
```bash
# Install GPU support
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Run with GPU
uv run python run.py batch /path/to/photos /path/to/output \
  --method ai \
  --device cuda
```

### Quality-First Settings
```bash
# Maximum quality with extensive checks
uv run python run.py batch /path/to/photos /path/to/output \
  --method ai \
  --workers 1 \
  --enhance
```

## Performance Optimization

### For 3000 Images

| Setting | Workers | Time | Memory | Quality |
|---------|---------|------|--------|---------|
| Speed Priority | 8-16 | 2-3h | 8GB | Good |
| Balanced | 4-6 | 4-5h | 4GB | Better |
| Quality Priority | 1-2 | 6-8h | 2GB | Best |

### System Requirements

**Minimum (Quick Mode)**
- CPU: 4 cores
- RAM: 8GB
- Storage: 2x photo collection size

**Recommended (Hybrid Mode)**
- CPU: 8 cores
- RAM: 16GB
- Storage: 3x photo collection size

**Optimal (AI Mode)**
- CPU: 8+ cores or GPU
- RAM: 32GB
- GPU: NVIDIA with 8GB VRAM (optional)
- Storage: 3x photo collection size

## Quality Metrics Explained

The tool uses several metrics to ensure quality:

### PSNR (Peak Signal-to-Noise Ratio)
- **>40 dB**: Excellent (minimal change)
- **30-40 dB**: Good (acceptable modifications)
- **<30 dB**: Review needed

### SSIM (Structural Similarity)
- **>0.95**: Excellent preservation
- **0.85-0.95**: Good quality
- **<0.85**: May need manual review

### Severity Score
- **0.0-0.2**: Minimal flare (may skip processing)
- **0.2-0.5**: Moderate (use traditional method)
- **0.5-1.0**: Severe (use AI method)

## Troubleshooting Quality Issues

### Images Look Over-Processed
```bash
# Reduce strength
uv run python run.py batch /path/to/photos /path/to/output \
  --method hybrid \
  --strength 0.5
```

### Some Flares Not Removed
```bash
# Increase strength or use AI
uv run python run.py batch /path/to/photos /path/to/output \
  --method ai \
  --strength 0.9
```

### Color Shifts
```bash
# Use GUI for manual color correction
uv run python run.py gui
# Adjust "Color Correction" slider
```

## Batch Quality Control

### Generate Quality Report
After processing, check:
```bash
cat output_folder/processing_report_*.json | python -m json.tool
```

### Identify Failed Images
```bash
# Find images with low quality scores
grep -l '"quality_score":.*0\.[0-4]' output_folder/processing_report_*.json
```

### Reprocess Failed Images
```bash
# Create list of failed images and reprocess with higher quality
uv run python run.py batch failed_images/ reprocessed/ \
  --method ai \
  --workers 1
```

## GUI Fine-Tuning

For images requiring manual adjustment:

1. **Open GUI**
   ```bash
   uv run python run.py gui
   ```

2. **Recommended Settings**
   - Removal Strength: 0.6-0.8
   - Mask Feathering: 30-50
   - Contrast Boost: 1.0-1.2
   - Color Correction: 0.9-1.1
   - Detail Enhancement: 0.3-0.5

3. **Workflow**
   - Load image
   - Click "Auto Adjust" first
   - Fine-tune sliders
   - Use "Compare" to check results
   - Save when satisfied

## Best Practices

1. **Test First**: Process 10-20 images first to verify settings
2. **Check Lighting**: Group similar lighting conditions
3. **Monitor Progress**: Check first results after 5 minutes
4. **Keep Originals**: Always use backup option
5. **Document Settings**: Save command used for future reference

## Expected Results by Photo Type

| Photo Type | Best Method | Typical Severity | Processing Time |
|------------|-------------|------------------|-----------------|
| Outdoor Ceremony | Traditional | 0.2-0.4 | Fast |
| Stage/Concert | AI | 0.6-0.9 | Slow |
| Indoor Reception | Hybrid | 0.3-0.6 | Medium |
| Golden Hour | Traditional | 0.1-0.3 | Fast |
| Direct Flash | AI | 0.7-1.0 | Slow |
| Natural Light | Traditional | 0.0-0.2 | Very Fast |