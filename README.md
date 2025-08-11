<div align="center">

![Smart Food Classification AI Banner](banner.png)

</div>

---

## ✨ Project Showcase

<div align="center">

| 🖼️ **Image Classification** | 🎥 **Video Analysis** | 📊 **Real-time Results** |
|:---------------------------:|:---------------------:|:------------------------:|
| Upload & classify food images instantly | Process videos frame-by-frame | Get confidence scores & statistics |
| *Support for JPG, PNG, BMP, TIFF* | *Support for MP4, AVI, MOV, MKV* | *Interactive charts & visualizations* |

</div>

---

## 🌟 Features

- **Multi-Input Support**: Classify food from both images and videos
- **101 Food Categories**: Recognizes a wide variety of food items including Apple pie, Pizza, Sushi, Tacos, and many more https://www.kaggle.com/datasets/kmader/food41
- **Real-time Processing**: Fast inference with confidence scores
- **Interactive Web Interface**: Beautiful Streamlit-based UI with animations and modern design
- **Video Analysis**: Frame-by-frame analysis with statistical summaries
- **High Accuracy**: Achieved 81.46% validation accuracy using Vision Transformer
- **GPU Acceleration**: Optimized for CUDA-enabled devices

## 🎯 Model Performance

- **Architecture**: Vision Transformer (ViT-Base-Patch16-224)
- **Training Accuracy**: 85.00%
- **Validation Accuracy**: 81.46%
- **Dataset**: 70,700 images (700 per class)
- **Classes**: 101 food categories

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Required Dependencies

```python
streamlit
torch
torchvision
transformers
opencv-python
numpy
pillow
pandas
scikit-learn
plotly
```

### Running the Application

1. **Clone the repository**
```bash
git clone https://github.com/youssef-sabri/smart-food-classification.git
cd smart-food-classification
```

2. **Download the pre-trained model**
   - Place `best_model.pth` in the root directory
   - Ensure `test_dataset.csv` is available for label encoding

3. **Launch the Streamlit app**
```bash
streamlit run App/APP.py
```

4. **Open your browser**
   - Navigate to `http://localhost:8501`
   - Upload an image or video to start classifying!

## 📁 Project Structure

```
smart-food-classification/
├── App/
│   └── APP.py                 # Main Streamlit application
├── ViT-Food-Classifier.ipynb  # Training notebook
├── best_model.pth            # Pre-trained model weights
├── test_dataset.csv          # Dataset labels for encoding
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🎨 User Interface

The application features a modern, animated web interface with:

- **Gradient backgrounds** and smooth animations
- **Confidence visualization** with animated progress bars
- **Real-time predictions** with percentage scores
- **Video analysis** with frame-by-frame processing
- **Statistical summaries** for video content
- **Interactive charts** using Plotly

## 🧠 Model Architecture

### Vision Transformer (ViT) Implementation

```python
class ViT(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__() 
        self.config = ViTConfig(
            num_labels=num_classes,
            layer_norm_eps=1e-6,
        )
        self.model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            config=self.config,
            ignore_mismatched_sizes=True
        )
```

### Key Features:

- **Transfer Learning**: Pre-trained on ImageNet, fine-tuned on food dataset
- **Data Augmentation**: Advanced preprocessing pipeline
- **Mixed Precision Training**: Using automatic mixed precision for efficiency
- **Progressive Unfreezing**: Gradual unfreezing of layers during training
- **Label Smoothing**: Reduces overfitting with smoothed labels

## 📊 Supported Food Categories

The model can classify 101 different food items including:

- **Appetizers**: Bruschetta, Deviled eggs, Fried calamari
- **Main Courses**: Pizza, Hamburger, Spaghetti Bolognese, Fish and chips
- **Desserts**: Apple pie, Tiramisu, Ice cream, Cheesecake
- **International**: Sushi, Pad thai, Tacos, Ramen, Pho
- **And many more...**

## 🔧 Technical Details

### Image Processing Pipeline

1. **Resize**: Images resized to 224x224 pixels
2. **Normalization**: Pixel values normalized to [-1, 1] range
3. **Color Space**: RGB color space conversion
4. **Tensor Conversion**: PyTorch tensor format

### Training Configuration

- **Optimizer**: AdamW with differential learning rates
- **Scheduler**: Cosine annealing with linear warmup
- **Loss Function**: Cross-entropy with label smoothing (0.1)
- **Batch Size**: 64
- **Epochs**: 20 with early stopping
- **Data Split**: 70% train, 20% validation, 10% test

## 📈 Performance Metrics

### Training Results
- **Final Training Loss**: 1.3136
- **Final Validation Loss**: 1.3903
- **Training Accuracy**: 85.00%
- **Validation Accuracy**: 81.46%

### Model Features
- **Gradient Clipping**: Prevents exploding gradients
- **Mixed Precision**: Faster training with FP16
- **Early Stopping**: Prevents overfitting
- **Model Checkpointing**: Saves best performing model

## 🎥 Video Analysis

The application can process video files and provide:

- **Frame-by-frame analysis** (every 10th frame)
- **Most common predictions** with percentages
- **Detection frequency charts**
- **Confidence score distributions**
- **Statistical summaries**

## 📱 Usage Examples

### Image Classification
1. Select "🖼️ Image" from the sidebar
2. Upload an image (JPG, PNG, BMP, TIFF)
3. View real-time prediction with confidence score

### Video Analysis
1. Select "🎥 Video" from the sidebar
2. Upload a video file (MP4, AVI, MOV, MKV)
3. Click "🚀 Analyze Video"
4. View comprehensive analysis results

## 🛠️ Development

### Training Your Own Model

1. **Prepare your dataset** following the structure in the notebook
2. **Run the training notebook** `ViT-Food-Classifier.ipynb`
3. **Adjust hyperparameters** as needed
4. **Save the trained model** as `best_model.pth`

### Customization

- **Add new food categories**: Extend the dataset and retrain
- **Modify UI**: Edit the Streamlit app styling and layout
- **Improve preprocessing**: Enhance image transformation pipeline
- **Optimize performance**: Adjust batch sizes and model architecture

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request


## 🙏 Acknowledgments

- **Hugging Face** for the Vision Transformer implementation
- **Food-101 Dataset** for providing the training data
- **Streamlit** for the amazing web framework
- **PyTorch** for the deep learning framework

---

<div align="center">

## 🏆 **Why Choose Smart Food Classification AI?**

<table>
<tr>
<td align="center">
<img src="https://img.shields.io/badge/🎯-High%20Accuracy-success?style=for-the-badge" alt="High Accuracy"><br>
<strong>81.46% Validation Accuracy</strong><br>
<em>State-of-the-art Vision Transformer</em>
</td>
<td align="center">
<img src="https://img.shields.io/badge/⚡-Real%20Time-orange?style=for-the-badge" alt="Real Time"><br>
<strong>Lightning Fast Inference</strong><br>
<em>Optimized for GPU acceleration</em>
</td>
<td align="center">
<img src="https://img.shields.io/badge/🎨-Modern%20UI-purple?style=for-the-badge" alt="Modern UI"><br>
<strong>Beautiful Interface</strong><br>
<em>Streamlit with animations</em>
</td>
</tr>
</table>

</div>

---

</div>

**Made with ❤️ and 🤖 AI**

*Transforming the future of food recognition, one bite at a time!* 🍽️

</div>