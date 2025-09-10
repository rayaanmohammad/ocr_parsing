import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance
import easyocr
import numpy as np
import time
import torch

reader = easyocr.Reader(['en'], gpu=True)

st.title("OCR Text Extraction App (With GPU)")

st.write("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    st.write("GPU Name:", torch.cuda.get_device_name(0))

uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Set confidence threshold for text filtering
confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3)

if uploaded_image:
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocessing: Convert to grayscale (black and white)
    grayscale_image = image.convert("L")  # "L" mode converts to grayscale

    # Enhance contrast
    contrast_enhancer = ImageEnhance.Contrast(grayscale_image)
    enhanced_image = contrast_enhancer.enhance(3.0)  # Adjust the factor as needed

    st.image(enhanced_image, caption="Preprocessed Image", use_container_width=True)

    # Convert the enhanced image to a NumPy array
    image_np = np.array(enhanced_image)

    with st.spinner("Extracting text using GPU..."):
        start_time = time.time()
        result = reader.readtext(image_np)
        end_time = time.time()

    processing_time = end_time - start_time
    st.write("Processing Time (seconds):", processing_time)

    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)

    filtered_text = []
    current_sentence = []
    previous_y = -10  # A starting point for the first word
    vertical_gap_threshold = 5

    for (bbox, text, confidence) in result:
        if confidence > confidence_threshold:
            # Get bounding box coordinates
            top_left = tuple(map(int, bbox[0]))
            bottom_right = tuple(map(int, bbox[2]))

            # Draw bounding box and text
            draw.rectangle([top_left, bottom_right], outline="red", width=2)
            draw.text((top_left[0], top_left[1] - 10), text, fill="red")

            # Check vertical proximity to group words into sentences
            y = top_left[1]
            h = bottom_right[1] - top_left[1]

            # If current text is further down than the threshold, start a new sentence
            if abs(y - previous_y) > vertical_gap_threshold:  # Adjust vertical gap threshold here
                if current_sentence:
                    filtered_text.append(" ".join(current_sentence))  # Add current sentence to list
                current_sentence = [text]  # Start a new sentence
            else:
                current_sentence.append(text)  # Continue appending text in current sentence

            previous_y = y
            vertical_gap_threshold = h // 2  # Update the bottom position for the next word

    # Add the last sentence if available
    if current_sentence:
        filtered_text.append(" ".join(current_sentence))

    st.image(image_with_boxes, caption="Image with Detected Text", use_container_width=True)

    # Display filtered text
    st.text_area("Filtered Extracted Text", "\n".join(filtered_text), height=150)
