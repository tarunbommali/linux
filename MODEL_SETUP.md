# 🚀 AI Selfie Studio - Model Setup Guide

## 📋 Overview
This project uses **custom AI models** for realistic selfie generation with face preservation.

## 🎯 Model Stack

### Level 1: Background Transformation
- **Stable Diffusion 1.5** (4GB) or **SDXL** (7GB)
- **InsightFace** for face detection & preservation
- **IP-Adapter Face** for identity locking (optional advanced)
- **ControlNet** for pose preservation (optional advanced)

### Level 2: Motion Generation
- **AnimateDiff** (recommended for production)
- **OpenCV** motion simulation (current fallback)

## 🔧 Setup Instructions

### Option 1: Quick Start (Demo Mode)
The app works out-of-the-box with **simulated processing** (no model download needed).

```bash
# Backend already running in demo mode
python backend/main.py
```

### Option 2: Load Real Models

#### Step 1: Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

#### Step 2: Enable Model Loading
Edit `backend/ml_pipeline.py` and uncomment the last line:
```python
# Change this:
# ai_pipeline.load_models()

# To this:
ai_pipeline.load_models()
```

#### Step 3: First Run (Downloads Models)
```bash
python main.py
```

**Note:** First run will download ~4-7GB of models from HuggingFace to `models/` directory.

## 📦 Model Sources

All models are sourced from **HuggingFace** (open-source, free):

- Stable Diffusion 1.5: `runwayml/stable-diffusion-v1-5`
- SDXL: `stabilityai/stable-diffusion-xl-base-1.0`
- InsightFace: `buffalo_l` model
- AnimateDiff: `guoyww/animatediff-motion-adapter-v1-5-2`

## 🎨 Custom Training (Advanced)

### For Face Identity Lock
Use **DreamBooth** or **LoRA** training:

```bash
# Example with Kohya DreamBooth
accelerate launch train_dreambooth.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --instance_data_dir="dataset/person_images" \
  --output_dir="models/custom_face" \
  --instance_prompt="photo of sks person"
```

### Dataset Requirements
- **DreamBooth**: 10-30 images per person
- **LoRA**: 50-300 images
- **Background variety**: Use Kaggle/HuggingFace datasets

## 📊 Evaluation Metrics

### Face Preservation
- **InsightFace Similarity Score**: > 0.7 (good), > 0.85 (excellent)
- **Visual Inspection**: No distortion, correct identity

### Image Quality
- **SSIM**: > 0.8
- **LPIPS**: < 0.2
- **Human Review**: Realistic, natural lighting

## 🔗 Useful Resources

- HuggingFace Models: https://huggingface.co/models
- Kaggle Datasets: https://www.kaggle.com/datasets
- InsightFace Docs: https://github.com/deepinsight/insightface
- Diffusers Library: https://github.com/huggingface/diffusers

## ⚙️ Hardware Requirements

### Minimum (Demo Mode)
- CPU: Any modern processor
- RAM: 8GB
- Storage: 500MB

### Recommended (Full Models)
- GPU: NVIDIA RTX 3060+ (8GB VRAM)
- RAM: 16GB
- Storage: 20GB (for models + cache)

### Production
- GPU: NVIDIA A100 / RTX 4090
- RAM: 32GB
- Storage: 50GB

## 🚨 Troubleshooting

### Models not downloading?
Check internet connection and HuggingFace access.

### Out of memory?
- Reduce image resolution
- Use CPU mode (slower)
- Use SD 1.5 instead of SDXL

### Face not preserved?
- Increase face detection confidence
- Reduce `strength` parameter (0.5-0.6)
- Enable IP-Adapter Face

## 📝 License
Models are subject to their respective licenses (mostly Apache 2.0 / CreativeML).
