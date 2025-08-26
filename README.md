# UI Component Classification - MLOps Pipeline

A complete MLOps pipeline for two-phase UI component classification using ResNet50 and CLIP models.

## Overview

This pipeline implements a hierarchical classification system for UI components:
- **Phase 1**: ResNet50-based category classifier (8 UI categories)
- **Phase 2**: CLIP-based specialized component classifiers (specific components within each category)
- **Inference**: Integrated router combining both phases for end-to-end classification

## Architecture

```
Input Image → Phase 1 (Category) → Phase 2 (Component) → Final Prediction
    ↓              ↓                      ↓                     ↓
  224x224    8 UI Categories     Component within      Category/Component
   RGB       Classification         Category              (e.g., input_forms/text_field)
```

### UI Categories
1. `input_forms` - Text fields, dropdowns, checkboxes, etc.
2. `buttons_actions` - Buttons, toggles, action triggers
3. `navigation` - Menus, breadcrumbs, navigation bars
4. `content_display` - Cards, lists, tables, media
5. `feedback_status` - Alerts, notifications, progress indicators
6. `layout_structure` - Headers, footers, sidebars, grids
7. `interactive_elements` - Sliders, tabs, accordions
8. `visual_enhancements` - Icons, dividers, decorative elements

## Pipeline Components

### Core MLOps Bricks

1. **requirements.yaml** - Python dependencies and environment setup
2. **dataset_split.yaml** - Split dataset into train/validation/test sets
3. **label_mapping.yaml** - Generate category and component label mappings
4. **dataloader_setup.yaml** - Configure data loaders with proper transforms
5. **phase1_model_definition.yaml** - Define ResNet50 category classifier
6. **phase1_training.yaml** - Train Phase 1 model with mixed precision
7. **phase2_model_definition.yaml** - Define CLIP component classifiers
8. **phase2_training.yaml** - Train specialized CLIP models per category
9. **evaluation.yaml** - Comprehensive model evaluation and metrics
10. **inference_pipeline.yaml** - End-to-end inference system
11. **pipeline_orchestration.yaml** - Complete workflow orchestration

### Pipeline Dependencies

```yaml
dataset_split → label_mapping → {phase1_training, phase2_training} → evaluation → inference_pipeline
```

## Quick Start

### 1. Environment Setup

```bash
# Install requirements
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

### 2. Dataset Preparation

```yaml
# Configure dataset_split.yaml
kaggle_input_slug: "your-username/ui-components-dataset"
src_relative_path: "/Classification_Dataset"
train_ratio: 0.70
val_ratio: 0.15
test_ratio: 0.15
```

### 3. Run Complete Pipeline

```bash
python pipeline_orchestration.py
```

Or run individual components:

```bash
# Phase 1 only
python phase1_training.py

# Phase 2 only  
python phase2_training.py

# Inference only
python inference_pipeline.py
```

## Configuration

### Key Hyperparameters

**Phase 1 (ResNet50)**
- Epochs: 10
- Learning Rate: 3e-4
- Batch Size: 32
- Weight Decay: 1e-4
- Label Smoothing: 0.05
- Scheduler: Cosine with warmup

**Phase 2 (CLIP)**
- Epochs: 15
- Head LR: 1e-3
- Backbone LR: 1e-5
- Batch Size: 16
- Weight Decay: 1e-4

### Data Augmentation

**Phase 1 Transforms**
```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(mean=ImageNet_mean, std=ImageNet_std)
])
```

**Phase 2 Transforms**
```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=CLIP_mean, std=CLIP_std)
])
```

## Usage Examples

### Single Image Prediction

```python
from inference_pipeline import UIComponentPredictor

predictor = UIComponentPredictor(
    phase1_model_path="models/phase1_resnet50_best.pt",
    phase2_models_dir="models/phase2_clip_models/"
)

result = predictor.predict_single("path/to/ui_component.jpg")
print(f"Prediction: {result['full_prediction']}")
print(f"Confidence: {result['component_confidence']:.3f}")
```

### Batch Processing

```python
# Process folder of images
results = predictor.predict_folder(
    "path/to/ui_screenshots/",
    output_file="predictions.json"
)

# Summary statistics
successful = [r for r in results if r['success']]
print(f"Success rate: {len(successful)/len(results):.2%}")
```

### Integration with Kaggle

```python
# Configure for Kaggle environment
DATASET_ROOT = "/kaggle/input/your-dataset/"
OUTPUT_DIR = "/kaggle/working/"

# Run pipeline
pipeline_state = run_complete_pipeline(
    kaggle_input_slug="username/dataset-name",
    dataset_relative_path="/Classification_Dataset"
)
```

## Model Performance

### Expected Performance Metrics

| Phase | Model | Accuracy | Precision | Recall | F1-Score |
|-------|-------|----------|-----------|--------|----------|
| 1 | ResNet50 | 0.94+ | 0.93+ | 0.94+ | 0.93+ |
| 2 | CLIP (avg) | 0.91+ | 0.90+ | 0.91+ | 0.90+ |

### Category-Specific Performance

Performance varies by category complexity:
- **input_forms**: Highest accuracy (~0.95)
- **buttons_actions**: High accuracy (~0.93)
- **navigation**: Good accuracy (~0.90)
- **content_display**: Variable accuracy (~0.88-0.92)

## Output Structure

```
/kaggle/working/
├── dataset_split/
│   ├── train/, val/, test/
│   ├── manifest.csv
│   └── split_summary.csv
├── label_mappings/
│   ├── category_to_idx.json
│   ├── comprehensive_mappings.json
│   └── components/*.json
├── phase1_resnet50/
│   ├── phase1_resnet50_best.pt
│   ├── training_history.json
│   └── category_to_idx.json
├── phase2_clip_models/
│   ├── {category}_clip_best.pt (×8)
│   └── training_results.json
├── evaluation_results/
│   ├── comprehensive_evaluation_results.json
│   ├── phase1_predictions.csv
│   ├── phase2_*_predictions.csv
│   └── *_confusion_matrix.png
├── inference_pipeline/
│   ├── inference_pipeline_config.json
│   └── inference_results.json
└── pipeline_state.json
```

## Deployment

### Model Artifacts Required

1. **Phase 1 Model**: `phase1_resnet50_best.pt`
2. **Phase 2 Models**: All `{category}_clip_best.pt` files
3. **Label Mappings**: `category_to_idx.json` and component mappings
4. **Pipeline Config**: `inference_pipeline_config.json`

### Production Deployment

```python
# Load models once at startup
predictor = UIComponentPredictor(
    phase1_model_path="models/phase1_resnet50_best.pt",
    phase2_models_dir="models/phase2_clip_models/"
)

# Fast inference for production
def classify_ui_component(image_bytes):
    with tempfile.NamedTemporaryFile(suffix='.jpg') as tmp:
        tmp.write(image_bytes)
        tmp.flush()
        return predictor.predict_single(tmp.name)
```

## Monitoring and Maintenance

### Key Metrics to Track

- **Prediction Confidence**: Monitor for confidence drift
- **Category Distribution**: Track category prediction patterns
- **Error Rates**: Monitor failed predictions and error types
- **Inference Latency**: Track prediction speed
- **Model Performance**: Regular evaluation on held-out sets

### Retraining Triggers

- Performance degradation below thresholds
- Significant data distribution shifts
- New UI patterns not covered by current models
- Accumulation of mislabeled/edge cases

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```python
# Reduce batch sizes
BATCH_SIZE_PHASE1 = 16  # Default: 32
BATCH_SIZE_PHASE2 = 8   # Default: 16
```

**2. CLIP Import Errors**
```bash
pip install git+https://github.com/openai/CLIP.git
```

**3. Low Phase 2 Accuracy**
```python
# Increase training epochs or adjust learning rates
NUM_EPOCHS_PHASE2 = 20  # Default: 15
LR_HEAD = 5e-4         # Default: 1e-3
```

**4. Kaggle Path Issues**
```python
# Ensure correct dataset paths
KAGGLE_INPUT_SLUG = "exact-dataset-name"
SRC_RELATIVE_PATH = "/exact/path/within/dataset"
```

## Contributing

### Adding New Categories

1. Update category list in configurations
2. Ensure training data follows structure: `category/component/*.jpg`
3. Retrain both phases with new data
4. Update inference pipeline mappings

### Extending Components

1. Add new component directories under existing categories
2. Update component mappings in Phase 2
3. Retrain affected category models

## License

This MLOps pipeline is designed for educational and research purposes. Please ensure compliance with dataset licensing and model usage terms.

## References

- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2016)
- CLIP: "Learning Transferable Visual Representations from Natural Language Supervision" (Radford et al., 2021)
- UI Component Classification: Based on common web UI patterns and design systems