#!/bin/bash
#
# Quick runner script using uv
# Processes your 3000 event photos with optimal settings
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🎯 Lens Flare Removal Tool${NC}"
echo "=============================="
echo ""

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}📦 Installing uv...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.cargo/env
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}🔧 Setting up environment...${NC}"
    uv venv
    uv pip install -r requirements.txt
    echo -e "${GREEN}✓ Environment ready${NC}"
fi

# Parse command line arguments
if [ "$#" -eq 0 ]; then
    echo "Usage:"
    echo "  $0 quick <input_dir> <output_dir>  - Quick batch processing (3-4 hours)"
    echo "  $0 best <input_dir> <output_dir>   - Best quality (4-5 hours) ⭐ RECOMMENDED"
    echo "  $0 max <input_dir> <output_dir>    - Maximum quality (6-8 hours)"
    echo "  $0 gui                             - Open GUI editor"
    echo "  $0 single <input> <output>         - Process single image"
    echo ""
    echo "Example for your 3000 photos (BEST QUALITY):"
    echo "  $0 best ./event_photos ./processed"
    exit 1
fi

MODE=$1

case $MODE in
    best)
        if [ "$#" -ne 3 ]; then
            echo -e "${RED}Error: best mode requires input and output directories${NC}"
            echo "Usage: $0 best <input_dir> <output_dir>"
            exit 1
        fi
        
        INPUT_DIR=$2
        OUTPUT_DIR=$3
        
        if [ ! -d "$INPUT_DIR" ]; then
            echo -e "${RED}Error: Input directory does not exist: $INPUT_DIR${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}⭐ Starting BEST QUALITY processing...${NC}"
        echo "Input:  $INPUT_DIR"
        echo "Output: $OUTPUT_DIR"
        echo ""
        
        # Count images
        IMAGE_COUNT=$(find "$INPUT_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
        echo -e "Found ${YELLOW}$IMAGE_COUNT${NC} images to process"
        echo ""
        
        # Estimate time
        ESTIMATED_TIME=$((IMAGE_COUNT * 5 / 60))
        echo -e "Estimated processing time: ${YELLOW}~$ESTIMATED_TIME minutes${NC}"
        echo -e "${YELLOW}This mode provides the best quality results!${NC}"
        echo ""
        
        read -p "Continue? (y/n): " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Cancelled."
            exit 0
        fi
        
        echo ""
        echo -e "${GREEN}Processing with best quality settings...${NC}"
        uv run python run.py batch "$INPUT_DIR" "$OUTPUT_DIR" \
            --method hybrid \
            --workers 4 \
            --resume
        
        echo ""
        echo -e "${GREEN}✅ Best quality processing complete!${NC}"
        echo "Results saved to: $OUTPUT_DIR"
        ;;
        
    max)
        if [ "$#" -ne 3 ]; then
            echo -e "${RED}Error: max mode requires input and output directories${NC}"
            echo "Usage: $0 max <input_dir> <output_dir>"
            exit 1
        fi
        
        INPUT_DIR=$2
        OUTPUT_DIR=$3
        
        if [ ! -d "$INPUT_DIR" ]; then
            echo -e "${RED}Error: Input directory does not exist: $INPUT_DIR${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}🏆 Starting MAXIMUM QUALITY processing...${NC}"
        echo "Input:  $INPUT_DIR"
        echo "Output: $OUTPUT_DIR"
        echo ""
        
        # Count images
        IMAGE_COUNT=$(find "$INPUT_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
        echo -e "Found ${YELLOW}$IMAGE_COUNT${NC} images to process"
        echo ""
        
        # Estimate time
        ESTIMATED_TIME=$((IMAGE_COUNT * 7 / 60))
        echo -e "Estimated processing time: ${YELLOW}~$ESTIMATED_TIME minutes${NC}"
        echo -e "${YELLOW}This mode provides maximum quality but takes longer!${NC}"
        echo ""
        
        read -p "Continue? (y/n): " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Cancelled."
            exit 0
        fi
        
        echo ""
        echo -e "${GREEN}Processing with maximum quality (AI mode)...${NC}"
        uv run python run.py batch "$INPUT_DIR" "$OUTPUT_DIR" \
            --method ai \
            --workers 2
        
        echo ""
        echo -e "${GREEN}✅ Maximum quality processing complete!${NC}"
        echo "Results saved to: $OUTPUT_DIR"
        ;;
        
    quick)
        if [ "$#" -ne 3 ]; then
            echo -e "${RED}Error: quick mode requires input and output directories${NC}"
            echo "Usage: $0 quick <input_dir> <output_dir>"
            exit 1
        fi
        
        INPUT_DIR=$2
        OUTPUT_DIR=$3
        
        if [ ! -d "$INPUT_DIR" ]; then
            echo -e "${RED}Error: Input directory does not exist: $INPUT_DIR${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}🚀 Starting batch processing...${NC}"
        echo "Input:  $INPUT_DIR"
        echo "Output: $OUTPUT_DIR"
        echo ""
        
        # Count images
        IMAGE_COUNT=$(find "$INPUT_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
        echo -e "Found ${YELLOW}$IMAGE_COUNT${NC} images to process"
        echo ""
        
        # Estimate time
        ESTIMATED_TIME=$((IMAGE_COUNT * 4 / 60))
        echo -e "Estimated processing time: ${YELLOW}~$ESTIMATED_TIME minutes${NC}"
        echo ""
        
        read -p "Continue? (y/n): " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Cancelled."
            exit 0
        fi
        
        echo ""
        echo -e "${GREEN}Processing...${NC}"
        uv run python run.py quick "$INPUT_DIR" "$OUTPUT_DIR"
        
        echo ""
        echo -e "${GREEN}✅ Processing complete!${NC}"
        echo "Results saved to: $OUTPUT_DIR"
        ;;
        
    gui)
        echo -e "${GREEN}🎨 Launching GUI editor...${NC}"
        uv run python run.py gui
        ;;
        
    single)
        if [ "$#" -ne 3 ]; then
            echo -e "${RED}Error: single mode requires input and output files${NC}"
            echo "Usage: $0 single <input_file> <output_file>"
            exit 1
        fi
        
        INPUT_FILE=$2
        OUTPUT_FILE=$3
        
        if [ ! -f "$INPUT_FILE" ]; then
            echo -e "${RED}Error: Input file does not exist: $INPUT_FILE${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}Processing single image...${NC}"
        uv run python run.py single "$INPUT_FILE" "$OUTPUT_FILE" --method hybrid
        echo -e "${GREEN}✓ Done! Output saved to: $OUTPUT_FILE${NC}"
        ;;
        
    *)
        echo -e "${RED}Unknown mode: $MODE${NC}"
        echo "Available modes: quick, gui, single"
        exit 1
        ;;
esac