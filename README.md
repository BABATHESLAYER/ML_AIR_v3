# Military Aircraft Detection Dashboard

This project provides a complete pipeline for training a machine learning model to detect military aircraft using the YOLOv8 architecture and a user-friendly dashboard to visualize detections and training metrics.

## Prerequisites

Before you begin, ensure you have the following installed on your Windows machine:

1.  **Python 3.8 to 3.11**: [Download Python](https://www.python.org/downloads/)
    *   *Note: Ensure you check "Add Python to PATH" during installation.*
2.  **NVIDIA GPU Drivers**: Since you have an RTX 3050, ensure your drivers are up to date. [Download Drivers](https://www.nvidia.com/Download/index.aspx)
3.  **CUDA Toolkit (Optional but recommended)**: While the PyTorch installation below often handles CUDA, having the toolkit installed is good practice.

## Installation

### 1. Set up a Virtual Environment

Open your Command Prompt (cmd) or PowerShell and navigate to the project folder. Run the following commands to create and activate a virtual environment:

```bash
# Create virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
# For Command Prompt:
venv\Scripts\activate
# For PowerShell:
.\venv\Scripts\activate
```

### 2. Install PyTorch with GPU Support

To utilize your RTX 3050, you need the GPU-enabled version of PyTorch. Run this command:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
*Note: This assumes CUDA 12.1 support. If you have a different version, visit [pytorch.org](https://pytorch.org/get-started/locally/) to get the correct command.*

### 3. Install Other Dependencies

Install the remaining requirements (YOLOv8, Streamlit, etc.):

```bash
pip install -r requirements.txt
```

## Dataset Setup

You need to organize your dataset in the **YOLO format**. If you download the "Military Aircraft Detection Dataset" from Kaggle, it might already be in a structure like this, or you may need to arrange it.

### Expected Structure
```
dataset/
    data.yaml  (Optional, the script can generate a basic one if missing)
    train/
        images/
            img1.jpg
            ...
        labels/
            img1.txt
            ...
    val/
        images/
            ...
        labels/
            ...
```

### Configuration (.env)

1.  Copy the example environment file:
    ```bash
    copy .env.example .env
    ```
2.  Open `.env` in a text editor (Notepad, VS Code).
3.  Update `DATASET_DIR` to point to your dataset folder.
    *   Example: `DATASET_DIR=C:\Users\YourName\Downloads\MilitaryAircraftDataset`

## Training the Model

To train the model on your dataset, run:

```bash
python train.py
```

*   This script will verify your dataset structure.
*   It will download the base `yolov8n.pt` model automatically.
*   Training results (weights, graphs, confusion matrices) will be saved in `runs/detect/train/`.
*   **Note**: Training can take a while depending on the dataset size. With an RTX 3050, it should be reasonably fast.

## Running the Dashboard

Once training is complete (or if you just want to test the interface), run the dashboard:

```bash
streamlit run app.py
```

This will open a web browser (usually at `http://localhost:8501`).

### Dashboard Features

1.  **Inference Tab**:
    *   Upload an image of an aircraft.
    *   The model will detect the aircraft, draw a bounding box around it, and identify the class.
    *   You can adjust the confidence threshold in the sidebar.
2.  **Training Metrics Tab**:
    *   Visualizes the performance of your trained model.
    *   Shows the Confusion Matrix, Loss curves, and other metrics generated during training.

## Troubleshooting

*   **"Torch not compiled with CUDA enabled"**: This means you installed the CPU version of PyTorch. Uninstall it (`pip uninstall torch torchvision torchaudio`) and run the GPU installation command in step 2 again.
*   **"DLL load failed while importing..."**: This often happens if C++ Redistributables are missing. Install the [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170).
*   **Out of Memory (OOM)**: If training crashes with OOM, try reducing the batch size. In `train.py`, you can add `batch=8` or `batch=4` to the `model.train()` command.

