import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import tempfile
from transformers import ViTForImageClassification, ViTConfig
from torch import nn
from typing import Tuple, Any
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import time
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter

# Import the ViT class from your existing code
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
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).logits # type: ignore

def vit_transform(image: np.ndarray) -> torch.Tensor:
    """Transform image for ViT model"""
    img = cv2.resize(image, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = (img.astype(np.float32) / 255.0 - np.array([0.5, 0.5, 0.5])) / np.array([0.5, 0.5, 0.5])
    tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)
    return tensor

def load_model(num_classes: int) -> Tuple[ViT, torch.device]:
    """Load the trained model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViT(num_classes).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    return model, device

def process_image(image: np.ndarray, model: ViT, device: torch.device, label_encoder: LabelEncoder) -> Tuple[str, float]:
    """Process a single image and return predictions"""
    tensor = vit_transform(image).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)
        
    predicted_class = label_encoder.inverse_transform([prediction.item()])[0]
    return predicted_class, confidence.item()

def process_video_frame(frame: np.ndarray, model: ViT, device: torch.device, label_encoder: LabelEncoder) -> Tuple[str, float]:
    """Process a video frame and return predictions"""
    tensor = vit_transform(frame).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)
        
    predicted_class = label_encoder.inverse_transform([prediction.item()])[0]
    return predicted_class, confidence.item()

def create_prediction_chart(predictions: list, confidences: list) -> go.Figure:
    """Create a bar chart for top predictions"""
    fig = go.Figure(data=[
        go.Bar(x=predictions, y=confidences, 
               marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
    ])
    fig.update_layout(
        title="Top Predictions",
        xaxis_title="Food Items",
        yaxis_title="Confidence (%)",
        height=400,
        showlegend=False
    )
    return fig

def main() -> None:
    st.set_page_config(
        page_title="Smart Food Classification",
        page_icon="🍕",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Enhanced CSS with animations and better styling
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        .main {
            font-family: 'Inter', sans-serif;
            padding: 2rem;
        }
        
        .title {
            text-align: center;
            color: #2c3e50;
            padding: 30px;
            border-radius: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            animation: fadeInUp 0.8s ease-out;
        }
        
        .title h1 {
            color: white;
            font-weight: 700;
            margin-bottom: 10px;
            font-size: 2.5rem;
        }
        
        .title p {
            color: rgba(255,255,255,0.9);
            font-size: 1.1rem;
            margin: 0;
        }
        
        .prediction-box {
            padding: 30px;
            border-radius: 20px;
            background: linear-gradient(135deg, #f6f8f9 0%, #e5ebee 100%);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
            margin: 20px 0;
            border: 1px solid rgba(255,255,255,0.2);
            animation: slideInRight 0.6s ease-out;
        }
        
        .confidence-bar {
            height: 25px;
            background-color: #e9ecef;
            border-radius: 15px;
            overflow: hidden;
            margin: 15px 0;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #4CAF50, #8BC34A);
            transition: width 1s ease-in-out;
            border-radius: 15px;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            margin: 10px 0;
        }
        
        .sidebar .sidebar-content {
            background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
        }
        
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 12px 24px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .file-uploader {
            border: 2px dashed #667eea;
            border-radius: 15px;
            padding: 20px;
            text-align: center;
            background: rgba(102, 126, 234, 0.05);
        }
        
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes slideInRight {
            from {
                opacity: 0;
                transform: translateX(30px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        .stAlert {
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #667eea;
        }
        
        .progress-container {
            background: rgba(102, 126, 234, 0.1);
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Enhanced header with gradient and animations
    st.markdown("""
        <div class="title">
            <h1>🍕 Smart Food Classification AI</h1>
            <p>Advanced AI-powered food recognition system</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with enhanced styling
    with st.sidebar:
        st.markdown("""
            <div style="text-align: center; padding: 20px;">
                <h2 style="color: #2c3e50; margin-bottom: 20px;">🎯 Upload & Analyze</h2>
            </div>
        """, unsafe_allow_html=True)
        
        # Input type selection with better styling
        st.markdown("### 📁 Select Input Type")
        input_type = st.radio(
            "Choose your input:",
            ["🖼️ Image", "🎥 Video"],
            index=0,
            label_visibility="collapsed"
        )
        
        # File upload with enhanced styling
        if "Image" in input_type:
            st.markdown("### 📸 Upload Image")
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                help="Supported formats: JPG, PNG, BMP, TIFF"
            )
        else:
            st.markdown("### 🎬 Upload Video")
            uploaded_file = st.file_uploader(
                "Choose a video file",
                type=['mp4', 'avi', 'mov', 'mkv'],
                help="Supported formats: MP4, AVI, MOV, MKV"
            )
    
    # Load model and label encoder
    @st.cache_resource
    def load_model_and_encoder():
        df = pd.read_csv("test_dataset.csv")  # type: ignore
        le = LabelEncoder()
        le.fit(df['label'])  # type: ignore
        num_classes = len(df['label'].unique())  # type: ignore
        model, device = load_model(num_classes)
        return model, device, le
    
    with st.spinner("Loading AI model..."):
        model, device, le = load_model_and_encoder()
    
    # Main content area
    if uploaded_file is not None:
        if "Image" in input_type:
            # Enhanced image processing
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("<h3 style='text-align: center; color: #2c3e50;'>📸 Original Image</h3>", unsafe_allow_html=True)
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True, caption="Uploaded Image")
                
                # Convert PIL Image to CV2 format
                image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Add processing animation
                with st.spinner("🤖 AI is analyzing your image..."):
                    time.sleep(0.5)  # Simulate processing time
                    predicted_class, confidence = process_image(image_cv, model, device, le)
                
            with col2:
                st.markdown("<h3 style='text-align: center; color: #2c3e50;'>🎯 Analysis Results</h3>", unsafe_allow_html=True)
                
                # Enhanced results display
                st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style='color: #2c3e50; margin-bottom: 20px; text-align: center;'>
                            🏷️ {predicted_class}
                        </h2>
                        <p style='color: #666; margin-bottom: 15px; text-align: center; font-weight: 600;'>
                            AI Confidence Score
                        </p>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {confidence*100}%;"></div>
                        </div>
                        <p style='text-align: center; color: #2c3e50; font-weight: 700; font-size: 1.2rem;'>
                            {confidence*100:.1f}%
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Metrics display
                col_metric1, col_metric2 = st.columns(2)
                with col_metric1:
                    st.metric("Confidence", f"{confidence*100:.1f}%")
                with col_metric2:
                    st.metric("Prediction", predicted_class)
        
        else:  # Video processing
            st.markdown("<h3 style='text-align: center; color: #2c3e50;'>🎬 Video Preview</h3>", unsafe_allow_html=True)
            
            # Create temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            
            # Video preview with enhanced styling
            col_video1, col_video2 = st.columns([2, 1])
            with col_video1:
                st.video(tfile.name)
            with col_video2:
                st.markdown("""
                    <div style="padding: 20px; background: rgba(102, 126, 234, 0.1); border-radius: 10px;">
                        <h4>📊 Video Analysis</h4>
                        <p>Click 'Analyze Video' to process frames and identify food items.</p>
                    </div>
                """, unsafe_allow_html=True)
            
            # Enhanced video analysis button
            if st.button("🚀 Analyze Video", type="primary", use_container_width=True):
                with st.spinner("🎬 Processing video frames..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    cap = cv2.VideoCapture(tfile.name)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    duration = frame_count / fps if fps > 0 else 0
                    
                    # Display video info
                    col_info1, col_info2, col_info3 = st.columns(3)
                    with col_info1:
                        st.metric("Total Frames", f"{frame_count:,}")
                    with col_info2:
                        st.metric("Duration", f"{duration:.1f}s")
                    with col_info3:
                        st.metric("FPS", f"{fps:.1f}")
                    
                    # Process frames with enhanced progress
                    results = []
                    processed_frames = 0
                    
                    for i in range(0, frame_count, 10):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                        ret, frame = cap.read()
                        if ret:
                            predicted_class, confidence = process_video_frame(frame, model, device, le)
                            results.append((predicted_class, confidence))
                            processed_frames += 1
                            
                            # Update progress with enhanced display
                            progress = (i + 1) / frame_count
                            progress_bar.progress(progress)
                            status_text.markdown(f"""
                                <div class="progress-container">
                                    <p><strong>Processing frame {i+1:,}/{frame_count:,}</strong></p>
                                    <p>Detected: {predicted_class} ({confidence*100:.1f}%)</p>
                                </div>
                            """)
                    
                    cap.release()
                    
                    # Enhanced results display
                    st.markdown("<h3 style='text-align: center; color: #2c3e50;'>📊 Video Analysis Summary</h3>", unsafe_allow_html=True)
                    
                    # Get predictions and create charts
                    predictions = [result[0] for result in results]
                    confidences = [result[1] * 100 for result in results]
                    
                    # Most common prediction
                    most_common = Counter(predictions).most_common(3)
                    
                    # Display top 3 predictions
                    col_top1, col_top2, col_top3 = st.columns(3)
                    
                    for i, (food, count) in enumerate(most_common[:3]):
                        percentage = (count / len(results)) * 100
                        with [col_top1, col_top2, col_top3][i]:
                            st.markdown(f"""
                                <div class="metric-card">
                                    <h3>{food}</h3>
                                    <h2>{percentage:.1f}%</h2>
                                    <p>Detected {count} times</p>
                                </div>
                            """, unsafe_allow_html=True)
                    
                    # Create prediction distribution chart
                    if len(most_common) > 1:
                        food_names = [item[0] for item in most_common]
                        food_counts = [item[1] for item in most_common]
                        
                        fig = px.bar(
                            x=food_names, 
                            y=food_counts,
                            title="Food Detection Distribution",
                            labels={'x': 'Food Items', 'y': 'Detection Count'},
                            color=food_counts,
                            color_continuous_scale='viridis'
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
    
    else:
        # Welcome screen when no file is uploaded
        st.markdown("""
            <div style="text-align: center; padding: 60px 20px;">
                <h2 style="color: #2c3e50; margin-bottom: 30px;">🎯 Welcome to Smart Food Classification</h2>
                <p style="color: #666; font-size: 1.1rem; margin-bottom: 40px;">
                    Upload an image or video to get started with AI-powered food recognition
                </p>
                <div style="display: flex; justify-content: center; gap: 40px; margin-top: 40px;">
                    <div style="text-align: center;">
                        <h3>🖼️ Image Analysis</h3>
                        <p>Upload a single image for instant food identification</p>
                    </div>
                    <div style="text-align: center;">
                        <h3>🎥 Video Analysis</h3>
                        <p>Process video files to identify food across multiple frames</p>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()