import streamlit as st
from PIL import Image, ImageDraw
import easyocr
import numpy as np
import time
import torch

reader = easyocr.Reader(['en'], gpu=False)

st.title("OCR Text Extraction App (Without GPU)")

st.write("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    st.write("GPU Name:", torch.cuda.get_device_name(0))

uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3)

if uploaded_image:
    
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    image_np = np.array(image)

    with st.spinner("Extracting text using CPU..."):
        start_time = time.time()
        result = reader.readtext(image_np)
        end_time = time.time()

    processing_time = end_time - start_time
    st.write("Processing Time (seconds):", processing_time)

    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)
    for (bbox, text, confidence) in result:
        if confidence > confidence_threshold:
            top_left = tuple(map(int, bbox[0]))
            bottom_right = tuple(map(int, bbox[2]))
            draw.rectangle([top_left, bottom_right], outline="red", width=2)
            draw.text((top_left[0], top_left[1] - 10), text, fill="red")

    st.image(image_with_boxes, caption="Image with Detected Text", use_container_width=True)

    filtered_text = "\n".join([text for _, text, confidence in result if confidence > confidence_threshold])
    st.text_area("Filtered Extracted Text", filtered_text, height=150)
