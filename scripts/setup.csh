#!/usr/bin/env tcsh
# Quick setup script for vLLM Lite (csh/tcsh version)

echo "=========================================="
echo "vLLM Lite - Quick Setup (tcsh)"
echo "=========================================="
echo ""

# Check Python version
echo "1. Checking Python version..."
python3 --version

# Create virtual environment if not exists
if (! -d venv) then
    echo ""
    echo "2. Creating virtual environment..."
    python3 -m venv venv
else
    echo ""
    echo "2. Virtual environment already exists"
endif

# Activate virtual environment
echo ""
echo "3. Activating virtual environment..."
source venv/bin/activate.csh

# Upgrade pip
echo ""
echo "4. Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "5. Installing dependencies..."
pip install -r requirements.txt

# Install package in development mode
echo ""
echo "6. Installing vllm-lite in development mode..."
pip install -e .

# Verify installation
echo ""
echo "7. Verifying installation..."
python scripts/verify_system.py

echo ""
echo "=========================================="
echo "✓ Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Activate: source venv/bin/activate.csh"
echo "  2. Run tests: pytest tests/ -v"
echo "  3. Try example: python examples/basic_inference.py"
echo ""
