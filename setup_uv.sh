#!/bin/bash
#
# Setup script for lens flare remover using uv
#

echo "🚀 Setting up Lens Flare Remover with uv..."
echo "==========================================="

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.cargo/env
fi

echo "✓ uv is installed"

# Create virtual environment with uv
echo ""
echo "📦 Creating virtual environment..."
uv venv

# Activate virtual environment
echo "✓ Virtual environment created"
echo ""
echo "🔧 Installing dependencies..."

# Install dependencies using uv
uv pip install -r requirements.txt

# For GPU support (optional)
echo ""
read -p "Do you want to install GPU support for faster AI processing? (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Installing PyTorch with CUDA support..."
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
fi

# Install dev dependencies (optional)
echo ""
read -p "Do you want to install development dependencies? (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Installing development dependencies..."
    uv pip install pytest black ruff mypy
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  source .venv/bin/activate"
echo ""
echo "To process your images, run:"
echo "  python run.py quick /path/to/photos /path/to/output"
echo ""
echo "For GUI mode, run:"
echo "  python run.py gui"