> **Companion Code for [*Mobile Computational Photography: From Sensors to AI-Native Imaging*](https://www.amazon.com/Mobile-Computational-Photography-Jianfeng-Ren/dp/9819595215)** (Jianfeng Ren & Junwei Han, Springer, Jan 2027 · ISBN `978-981-95-9521-1` · **$64.99 on Amazon**)  
> **Chapter 7 — Auto White Balance System Implementation** · Browse all 10 modules, visual demos, and the full 26-chapter TOC in the [**Main Companion Repository**](https://github.com/JeffRen1977/mobile_computational_photograph).

---

# Auto White Balance System

A comprehensive implementation of Auto White Balance (AWB) for computational photography, designed for educational purposes and production use.

## 📚 For Book Readers: Chapter 7 of "Mobile Computational Photography"

This codebase accompanies **Chapter 7** of "Mobile Computational Photography" on Auto White Balance. It provides:

- **Complete AWB implementation** with multiple algorithms
- **Real-world examples** using actual sensor data
- **Educational documentation** explaining concepts step-by-step
- **Production-ready code** suitable for camera systems

## 🚀 Quick Start

### Step 1: Installation

The code should run inside a virtual environment located one directory above this project.

**Setup virtual environment:**

```bash
# Option 1: Use the setup script (recommended)
./examples/setup_venv.sh

# Option 2: Manual setup
python3 -m venv ../virtual_env
source ../virtual_env/bin/activate
pip install -r requirements.txt
```

**Expected directory structure:**
```
Mobile_Computational_photograph/
├── virtual_env/          # Shared virtual environment
└── AutoWhiteBalance/     # This project
    ├── src/
    ├── examples/
    └── ...
```

### Step 2: Running the Code

**Activate virtual environment:**
```bash
source ../virtual_env/bin/activate
```

**Run your first example:**

```bash
# Option 1: Use runner script (auto-activates venv)
./examples/run.sh basic

# Option 2: Manual execution
source ../virtual_env/bin/activate
python3 examples/basic_usage.py
```

**Test with real RAW data:**

```bash
# Using runner script
./examples/run.sh test

# Or manually
source ../virtual_env/bin/activate
python3 tests/test_real_data.py
```

**Run unit tests:**

```bash
source ../virtual_env/bin/activate
python3 -m pytest tests/ -v
```

## 🚀 Running the Code

### Step 1: Activate Virtual Environment

**Important:** Always activate the virtual environment before running any code:

```bash
# From AutoWhiteBalance directory
source ../virtual_env/bin/activate
```

You should see `(virtual_env)` in your terminal prompt when activated.

### Step 2: Run Examples

**Option A: Use the Runner Script (Recommended)**

The runner script automatically activates the virtual environment:

```bash
# Make script executable (first time only)
chmod +x examples/run.sh

# Run basic example
./examples/run.sh basic

# Test with real RAW sensor data
./examples/run.sh test

# Interactive menu
./examples/run.sh
```

**Option B: Run Scripts Directly**

```bash
# Activate virtual environment first
source ../virtual_env/bin/activate

# Run basic example
python3 examples/basic_usage.py

# Test with real RAW sensor data
python3 tests/test_real_data.py
```

### Step 3: View Results

After running, check the results:

```bash
# Basic example results
ls results/basic_example/

# Real data test results
ls results/awb_real_data_results/
```

### Quick Test

To verify everything works:

```bash
# Activate venv
source ../virtual_env/bin/activate

# Quick test
python3 -c "from src.awb_system import AutoWhiteBalanceSystem; print('✓ AWB system ready!')"
```

## 📖 Documentation Structure

```
docs/
├── README.md                  # Documentation overview
├── INTRODUCTION.md            # What is White Balance?
├── GETTING_STARTED.md         # Setup and first steps
├── TUTORIAL.md                # Step-by-step tutorial
├── USAGE.md                   # Detailed usage guide
├── CODE_ORGANIZATION.md       # Code structure explanation
├── CHAPTER_7_AWB_SYSTEM.md    # Book chapter mapping
├── TEST_RESULTS.md            # Test results and analysis
└── DOCUMENTATION_REVIEW.md    # Documentation review notes
```

**Start here**: Read `docs/INTRODUCTION.md` to understand white balance concepts.

## 📁 Project Structure

```
AutoWhiteBalance/
├── src/                    # Core AWB implementation
│   └── awb_system.py      # Main AWB system
├── examples/              # Example scripts
│   ├── basic_usage.py     # Simple AWB example
│   ├── analyzer_comparison.py  # Compare different analyzers
│   └── temporal_filtering.py  # Video AWB example
├── tests/                 # Test scripts
│   └── test_real_data.py  # Real RAW data testing
├── data/                  # Test data
│   └── *.raw             # RAW sensor data files
├── docs/                  # Documentation
│   ├── INTRODUCTION.md   # White balance concepts
│   ├── GETTING_STARTED.md # Setup and first steps
│   ├── TUTORIAL.md       # Step-by-step guide
│   ├── USAGE.md          # Detailed usage guide
│   └── CHAPTER_7_AWB_SYSTEM.md  # Book chapter mapping
├── results/               # Output results
│   └── awb_real_data_results/  # Test outputs
└── requirements.txt       # Python dependencies
```

## 🎓 Learning Path

### For Beginners

1. **Start with Concepts**: Read `docs/INTRODUCTION.md`
   - What is white balance?
   - Why do we need it?
   - How does it work?

2. **Try Simple Example**: Run `examples/basic_usage.py`
   - See AWB in action
   - Understand the basic workflow

3. **Learn Algorithms**: Read `docs/ALGORITHMS.md`
   - Gray world assumption
   - Face-aware AWB
   - Segmentation-based AWB
   - Machine learning approaches

4. **Follow Tutorial**: Read `docs/TUTORIAL.md`
   - Step-by-step implementation
   - Build your own AWB system

### For Advanced Users

1. **Study Implementation**: Read `src/awb_system.py`
   - Multi-analyzer framework
   - Trust-based fusion
   - Temporal filtering

2. **Test with Real Data**: Run `tests/test_real_data.py`
   - Process actual RAW sensor data
   - See production-quality results

3. **Customize**: Modify analyzers and fusion strategies
   - Add your own algorithms
   - Integrate with camera systems

## 🔬 Core Concepts

### What is Auto White Balance?

White balance corrects color casts caused by different light sources. The same white object appears:
- **Yellow** under incandescent light (warm, ~2700K)
- **White** under daylight (neutral, ~5500K)
- **Blue** under shade (cool, ~7000K)

AWB automatically adjusts RGB gains to make white objects appear white.

### How It Works

```
1. Capture → 2. Analyze → 3. Correct → 4. Display
   RAW data    Color stats   Apply gains   Final image
```

**Example**:
- Input: Scene lit by warm light (yellow cast)
- Analysis: Detects too much red/yellow
- Correction: Reduces red gain, increases blue gain
- Output: Neutral colors, white appears white

## 🛠️ Key Features

### Multi-Analyzer Framework

The system uses multiple analyzers and intelligently combines their results:

- **Heuristic Analyzer**: Gray world assumption
- **Face-Aware Analyzer**: Prioritizes skin tones
- **Segmentation Analyzer**: Region-specific correction
- **ML Analyzer**: Learning-based approach

### Trust-Based Fusion

Each analyzer provides:
- **Gains**: RGB correction values
- **CCT**: Color temperature estimate
- **Trust**: Confidence score (0-1)

The system combines analyzers weighted by their trust scores.

### Temporal Filtering

For video, smooth transitions prevent color flickering:
- IIR filter for gradual changes
- Convergence control for stability
- Scene change detection

## 📊 Example Results

### Real Sensor Data Test

**Input**: RAW10 sensor data (4032×3024, 12.2 MP)
**Processing Time**: 0.19ms (5,263 FPS capable)
**AWB Gains**: R=1.044, G=1.0, B=0.971
**Color Temperature**: 4726K (slightly cool daylight)

See `results/awb_real_data_results/` for visual comparisons.

## 📝 Code Examples

### Basic Usage

```python
import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__) or '.')

from src.awb_system import AutoWhiteBalanceSystem

# Initialize
awb = AutoWhiteBalanceSystem()

# Process image
image = cv2.imread('photo.jpg')
result = awb.process_frame(image, bv=5.0, scene="portrait")

# Apply correction
corrected = image.copy().astype(np.float32)
corrected[:, :, 0] *= result.gains[2]  # Blue
corrected[:, :, 1] *= result.gains[1]   # Green
corrected[:, :, 2] *= result.gains[0]   # Red
corrected = np.clip(corrected, 0, 255).astype(np.uint8)

print(f"Gains: {result.gains}")
print(f"CCT: {result.cct:.1f}K")
```

### Custom Analyzers

```python
import sys
import os
sys.path.insert(0, os.path.dirname(__file__) or '.')

from src.awb_system import (
    AutoWhiteBalanceSystem,
    HeuristicAnalyzer, 
    FaceAwareAnalyzer
)

# Use only specific analyzers
analyzers = [
    HeuristicAnalyzer(name="gray_world"),
    FaceAwareAnalyzer(name="face_priority")
]

awb = AutoWhiteBalanceSystem(analyzers=analyzers)
result = awb.process_frame(image, face_rois=[(100, 100, 80, 80)])
```

## 🔍 Understanding the Output

### AWB Gains

Gains are multipliers for each color channel:
- `[1.0, 1.0, 1.0]` = No correction needed
- `[1.2, 1.0, 0.9]` = Boost red, reduce blue (warm scene)
- `[0.9, 1.0, 1.1]` = Reduce red, boost blue (cool scene)

### Color Temperature (CCT)

Measured in Kelvin:
- **2700-3000K**: Warm (incandescent)
- **4000-5000K**: Neutral (fluorescent)
- **5500-6500K**: Daylight
- **7000K+**: Cool (shade/overcast)

### Trust Score

Confidence in the AWB decision (0.0 to 1.0):
- **> 0.7**: High confidence
- **0.4-0.7**: Moderate confidence
- **< 0.4**: Low confidence (may need manual adjustment)

## 📚 Further Reading

- **Introduction**: `docs/INTRODUCTION.md` - White balance fundamentals
- **Getting Started**: `docs/GETTING_STARTED.md` - Setup and first steps
- **Tutorial**: `docs/TUTORIAL.md` - Build your own AWB
- **Usage Guide**: `docs/USAGE.md` - Detailed usage guide
- **Code Organization**: `docs/CODE_ORGANIZATION.md` - Code structure explanation
- **Chapter Mapping**: `docs/CHAPTER_7_AWB_SYSTEM.md` - Book chapter reference

## 🧪 Testing

### Run Tests

```bash
# Test with real RAW data
python tests/test_real_data.py

# Check results
open results/awb_real_data_results/comparison.jpg
```

### Expected Output

- Original and corrected images
- Side-by-side comparison
- Detailed JSON results with all analyzer outputs

## 🤝 Contributing

This code is provided for educational purposes. Feel free to:
- Modify and experiment
- Add your own analyzers
- Integrate with camera systems
- Share improvements

## 📄 License

See LICENSE file for details.

## 🙏 Acknowledgments

This implementation is based on advanced AWB systems used in modern computational photography, adapted for educational clarity.

---

**For book readers**: Start with `docs/INTRODUCTION.md` to begin your white balance journey!
