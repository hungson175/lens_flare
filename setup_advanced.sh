#!/bin/bash
#
# Setup script for advanced AI lens flare removal
# Installs LaMa, Stable Diffusion, and SAM models
#

echo "🚀 Setting up Advanced AI Lens Flare Removal..."
echo "=============================================="

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}Installing uv...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.cargo/env
fi

# Create virtual environment if not exists
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    uv venv
fi

# Activate virtual environment
source .venv/bin/activate

echo -e "${GREEN}✓ Virtual environment ready${NC}"
echo ""

# Install advanced requirements
echo -e "${YELLOW}Installing advanced AI packages...${NC}"
echo "This may take several minutes as it downloads large models..."
echo ""

# Install base requirements first
uv pip install -r requirements.txt

# Install Stable Diffusion and related packages
echo -e "${YELLOW}Installing Stable Diffusion inpainting...${NC}"
uv pip install diffusers transformers accelerate safetensors

# Install additional AI packages
uv pip install omegaconf einops kornia

# Install Segment Anything
echo -e "${YELLOW}Installing Segment Anything Model (SAM)...${NC}"
uv pip install git+https://github.com/facebookresearch/segment-anything.git

# Check for CUDA
echo ""
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo -e "${GREEN}✓ CUDA detected!${NC}"
    echo -e "${YELLOW}Installing CUDA-optimized packages...${NC}"
    
    # Install xformers for memory-efficient attention
    uv pip install xformers
    
    # Install CUDA version of PyTorch if needed
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    
    DEVICE="cuda"
else
    echo -e "${YELLOW}No CUDA detected. Will use CPU (slower but still works)${NC}"
    DEVICE="cpu"
fi

# Create models directory
mkdir -p models

# Download model weights
echo ""
echo -e "${YELLOW}Downloading model weights...${NC}"

# Download SAM model
if [ ! -f "models/sam_vit_h_4b8939.pth" ]; then
    echo "Downloading SAM checkpoint (2.4GB)..."
    wget -q --show-progress -O models/sam_vit_h_4b8939.pth \
        https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    echo -e "${GREEN}✓ SAM model downloaded${NC}"
else
    echo -e "${GREEN}✓ SAM model already exists${NC}"
fi

# Download LaMa pretrained weights (if available)
if [ ! -f "models/lama_model.pth" ]; then
    echo ""
    echo -e "${YELLOW}Note: LaMa pretrained weights need to be downloaded separately${NC}"
    echo "Visit: https://github.com/saic-mdal/lama"
    echo "Or the model will use random initialization (less effective)"
fi

echo ""
echo -e "${GREEN}✅ Advanced setup complete!${NC}"
echo ""
echo "Available commands:"
echo ""
echo "1. Process with LaMa (good for complex patterns):"
echo -e "   ${YELLOW}uv run python advanced_ai_remover.py input.jpg output.jpg --method lama --device $DEVICE${NC}"
echo ""
echo "2. Process with Stable Diffusion (best quality, slower):"
echo -e "   ${YELLOW}uv run python advanced_ai_remover.py input.jpg output.jpg --method stable_diffusion --device $DEVICE${NC}"
echo ""
echo "3. Process with combined methods (recommended):"
echo -e "   ${YELLOW}uv run python advanced_ai_remover.py input.jpg output.jpg --method combined --device $DEVICE${NC}"
echo ""
echo "4. Batch processing:"
echo -e "   ${YELLOW}uv run python advanced_ai_remover.py ./input_dir ./output_dir --method combined --batch --device $DEVICE${NC}"
echo ""

# Test installation
echo -e "${YELLOW}Testing installation...${NC}"
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

try:
    import diffusers
    print(f'Diffusers: {diffusers.__version__}')
except:
    print('Diffusers: Not installed')

try:
    from segment_anything import sam_model_registry
    print('SAM: Installed')
except:
    print('SAM: Not installed')
"

echo ""
echo -e "${GREEN}Ready to remove lens flares with state-of-the-art AI!${NC}"