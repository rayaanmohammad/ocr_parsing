# OCR Text Extraction App

This repository contains two versions of an OCR Text Extraction App built using EasyOCR and Streamlit:
1. With GPU Acceleration (for systems with CUDA-compatible GPUs)
2. Without GPU Acceleration (for systems using only CPUs)

Features:
- Upload an image for OCR text extraction.
- Extracted text is filtered based on confidence threshold.
- Bounding boxes are drawn on the image around detected text.
- View the time taken for OCR processing.

Prerequisites:
1. Python: Version 3.7 or later.
2. CUDA Toolkit (if running the GPU version): Version 10.1 or later.
   - To check your CUDA installation:
     nvcc --version
3. Pip: Python package manager.

Installation:
1. Clone the repository:
   git clone https://github.com/rayaanmohammad/ocr_easyocr.git
   cd ocr_easyocr.git

2. Create a virtual environment (optional but recommended):
   python -m venv ocr_env
   source ocr_env/bin/activate  # For Linux/Mac
   ocr_env\Scripts\activate     # For Windows

3. Install dependencies:
   pip install -r requirements.txt

Dependencies:
- streamlit
- easyocr
- Pillow
- numpy
- torch
- torchvision

Note: Ensure that the installed `torch` version is compatible with your CUDA version.
You can find the correct combination here: https://pytorch.org/get-started/previous-versions/

Example for CUDA 11.8:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

Example for CUDA 12.x:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu12x

Running the App:
1. With GPU Acceleration:
   - Ensure your system has a CUDA-compatible GPU.
   - Run the app:
     streamlit run ocr_gpu.py

2. Without GPU Acceleration:
   - Run the app:
     streamlit run ocr_cpu.py

Testing Performance:
- Upload the same image in both the GPU and CPU versions of the app.
- Compare the processing time displayed for OCR extraction.
- A GPU should significantly reduce the processing time compared to a CPU.

Troubleshooting:
- If CUDA is not detected in the GPU version, verify CUDA installation:
   nvcc --version

- Use torch to check CUDA availability:
   import torch
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name(0))
