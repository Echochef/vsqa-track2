# Two-Stage Fine-Tuning for Visual Spatial Reasoning

**with Rejection Sampling and Viewpoint Transformation**

## 📋 Overview

This project implements a two-stage fine-tuning strategy for visual spatial reasoning tasks, combining rejection sampling and viewpoint transformation techniques to significantly enhance multimodal large language models' performance on complex multi-perspective reasoning tasks.

### Key Features

- **Comprehensive Dataset Construction**: Leverages public multimodal spatial reasoning benchmarks (3DSRBench, ViewSpatial-Bench, etc.) combined with synthetic data
- **Advanced Data Augmentation**: Employs LLM generation with self-consistency voting and rejection sampling for quality enhancement
- **Viewpoint Transformation**: Enhances multi-perspective reasoning generalization through entity perspective swapping
- **Efficient Fine-tuning**: Utilizes LoRA (Rank=512, Alpha=256) for parameter-efficient adaptation across 38B/32B/14B models
- **Ensemble Strategy**: Implements model ensemble voting for improved final accuracy
- **Chinese-specific Optimization**: Includes synonym mapping and post-processing for nuanced Chinese spatial expressions

---

## 🗂️ Data Preparation Pipeline

### Stage 1: Cold-start Training Set Construction
- **Benchmark Datasets**: 3DSRBench, DORI-Benchmark, OpenSpaces, OpenSpaces_MC_R1, SpaceOm, Spatial_MM_CoT, SpatialMQA, ViewSpatial-Bench
- **Translation**: GPT-4o for high-quality English-to-Chinese QA translation and paraphrasing
- **Synthetic Generation**: VQASynth toolkit generates ~10,000 spatial relation QA pairs from competition images
- **Scale**: ~170,000 total samples forming comprehensive cold-start training set

### Stage 2: Advanced Augmentation & Multi-view Extension
- **LLM Enhancement**: Leverages o3, Gemini2.5-Pro, and Claude4-Sonnet with scene/viewpoint-aware prompts
- **Self-Consistency**: 16 independent generations per sample with voting mechanism for quality selection
- **Rejection Sampling**: State-of-the-art models (Intern3-38B, Qwen2.5-32B) with temperature=1 for diversity
- **Viewpoint Transformation**: Entity perspective swapping to create novel QA pairs
- **Result**: High-quality, perspective-augmented dataset for robust multi-view reasoning

---

## 🚀 Model Training Details

### Model Selection
- **Intern3VL-38B** (38B parameters)
- **Intern3VL-14B** (14B parameters)  
- **Qwen2.5-32B-VL** (32B parameters)

### Training Strategy

| Model | Stage 1 | Stage 2 |
|-------|---------|---------|
| **Intern3VL-14B** | Full 170k dataset (Chinese + English) | 5 epochs on augmented dataset |
| **Intern3VL-38B** | 3 epochs on Chinese subset only | 5 epochs on augmented dataset |
| **Qwen2.5-32B-VL** | 3 epochs on Chinese subset only | 5 epochs on augmented dataset |

### Technical Details
- **Fine-tuning Method**: LoRA with Rank=512, Alpha=256
- **Stage 1 Resolution**: 448×448 (fundamental spatial awareness)
- **Stage 2 Resolution**: 1024×1024 (fine-grained spatial features)
- **Multi-turn Dialogue**: Consistent viewpoint preservation across conversation turns

---

## 🔧 Inference & Ensemble

### Infrastructure
- **Hardware**: 8× NVIDIA A100 80GB GPUs
- **Parallelization**: Data parallel inference acceleration

### Ensemble Strategy
- Independent predictions from all three models
- Three-model voting fusion for final results
- Post-processing enhancements:
  - Spatial synonym mapping (e.g., "front-right" → "right-front"/"front-right side")
  - Multi-turn viewpoint consistency maintenance

---

## 💻 Quick Start

### 1. Configure Model and Data Paths

Modify the following files with your paths:
- `internvl3_14b.sh`
- `internvl3_38b.sh`
- `qwen_32b.sh`

Example:
```bash
MODEL_PATH="/path/to/your/model"
IMAGE_PATH="/path/to/your/images"
```

### 2. Run Inference

Execute the main pipeline:
```bash
bash run.sh
```

### 3. Access Results

Final ensemble predictions will be saved to:
```
final_submit/ensemble_3_2.json
```

---

## 📊 Performance Highlights

Our two-stage approach with rejection sampling and viewpoint transformation demonstrates:
- Enhanced robustness to complex multi-view spatial reasoning
- Improved generalization through diverse data augmentation
- Effective handling of Chinese spatial expressions through targeted post-processing
- Superior performance via model ensemble voting

---

## 📄 License

This project is released under the MIT License.