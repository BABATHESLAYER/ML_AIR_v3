import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import os
from dotenv import load_dotenv
import glob

# Load environment variables
load_dotenv()
DEFAULT_MODEL_PATH = os.getenv('MODEL_PATH', 'runs/detect/train/weights/best.pt')

st.set_page_config(page_title="Aircraft Detection Dashboard", layout="wide")

st.title("Military Aircraft Detection Dashboard")

# Sidebar
st.sidebar.header("Configuration")
model_path = st.sidebar.text_input("Model Path", DEFAULT_MODEL_PATH)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

# Tabs
tab1, tab2 = st.tabs(["Inference", "Training Metrics"])

# --- TAB 1: INFERENCE ---
with tab1:
    st.header("Aircraft Detection")
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            
            # Create two columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, use_column_width=True)

            # Load model
            if not os.path.exists(model_path):
                st.error(f"Model not found at {model_path}. Please train the model first or check the path.")
            else:
                try:
                    model = YOLO(model_path)
                    
                    # Run inference
                    results = model.predict(image, conf=confidence_threshold)
                    
                    # Visualize results
                    # YOLOv8 results object has a plot() method that returns a numpy array (BGR)
                    # We convert it to RGB for PIL/Streamlit
                    res_plotted = results[0].plot()[:, :, ::-1] # BGR to RGB
                    
                    with col2:
                        st.subheader("Detected Output")
                        st.image(res_plotted, use_column_width=True, caption="Detected Objects")
                        
                    # Show detections as text/table
                    st.subheader("Detections")
                    boxes = results[0].boxes
                    if len(boxes) > 0:
                        detections = []
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            cls_name = model.names[cls_id]
                            conf = float(box.conf[0])
                            detections.append({"Class": cls_name, "Confidence": f"{conf:.2f}"})
                        st.table(detections)
                    else:
                        st.info("No objects detected.")
                        
                except Exception as e:
                    st.error(f"Error running inference: {e}")

        except Exception as e:
            st.error(f"Error loading image: {e}")

# --- TAB 2: METRICS ---
with tab2:
    st.header("Training Performance Metrics")
    
    # Attempt to find the training directory based on model path
    # Assuming standard structure: runs/detect/train/weights/best.pt
    # We want runs/detect/train/
    
    metrics_dir = None
    if os.path.exists(model_path):
        # Go up two levels from weights/best.pt
        candidate_dir = os.path.dirname(os.path.dirname(os.path.abspath(model_path)))
        if os.path.exists(os.path.join(candidate_dir, "results.csv")) or \
           os.path.exists(os.path.join(candidate_dir, "confusion_matrix.png")):
            metrics_dir = candidate_dir
    
    # Fallback to default if not found (maybe model moved?)
    if not metrics_dir and os.path.exists("runs/detect/train"):
        metrics_dir = os.path.abspath("runs/detect/train")

    if metrics_dir and os.path.exists(metrics_dir):
        st.success(f"Loading metrics from: {metrics_dir}")
        
        # Display Confusion Matrix
        cm_path = os.path.join(metrics_dir, "confusion_matrix.png")
        cm_norm_path = os.path.join(metrics_dir, "confusion_matrix_normalized.png")
        
        st.subheader("Confusion Matrix")
        col_cm1, col_cm2 = st.columns(2)
        if os.path.exists(cm_path):
            col_cm1.image(cm_path, caption="Confusion Matrix", use_column_width=True)
        if os.path.exists(cm_norm_path):
            col_cm2.image(cm_norm_path, caption="Normalized Confusion Matrix", use_column_width=True)
            
        # Display Results
        st.subheader("Training Results")
        results_path = os.path.join(metrics_dir, "results.png")
        if os.path.exists(results_path):
            st.image(results_path, caption="Loss and Metrics over Epochs", use_column_width=True)
            
        # Display other plots (F1, P, R curves)
        st.subheader("Other Metrics")
        curves = glob.glob(os.path.join(metrics_dir, "*_curve.png"))
        if curves:
            cols = st.columns(len(curves))
            for idx, curve_path in enumerate(curves):
                with cols[idx]:
                    st.image(curve_path, caption=os.path.basename(curve_path), use_column_width=True)
    else:
        st.warning("Could not find training metrics. Please ensure the model was trained and the 'runs' directory exists.")
        st.info(f"Searched in: {metrics_dir if metrics_dir else 'Unknown'}")
