import streamlit as st
from PIL import Image, ImageDraw
import pytesseract
import numpy as np
import time

# Streamlit app title
st.title("OCR Text Extraction App (Tesseract)")

# Allow single file upload
uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Set confidence threshold for text filtering
confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3)

if uploaded_image:
    # Display the image
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert image to numpy array for processing
    image_np = np.array(image)

    # Perform OCR using Tesseract and measure time
    with st.spinner("Extracting text..."):
        start_time = time.time()
        # Get OCR results in Tesseract's raw dictionary format
        results = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        end_time = time.time()

    # Display processing time
    processing_time = end_time - start_time
    st.write("Processing Time (seconds):", processing_time)

    # Draw bounding boxes on image
    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)

    filtered_text = []
    current_sentence = []
    previous_bottom = 0

    for i in range(len(results["text"])):
        confidence = float(results["conf"][i]) / 100 if results["conf"][i] != "-1" else 0.0
        if confidence > confidence_threshold:
            # Get bounding box coordinates
            x, y, w, h = (results["left"][i], results["top"][i], results["width"][i], results["height"][i])
            top_left = (x, y)
            bottom_right = (x + w, y + h)

            # Draw rectangle and add text
            draw.rectangle([top_left, bottom_right], outline="red", width=2)
            draw.text((x, y - 10), results["text"][i], fill="red")

            # Group words into sentences by checking vertical proximity
            if y > previous_bottom + 5:  # If the current word is far below the previous word
                # Save the sentence and start a new one
                if current_sentence:
                    filtered_text.append(" ".join(current_sentence))
                current_sentence = [results["text"][i]]
            else:
                # Otherwise, append to the current sentence
                current_sentence.append(results["text"][i])

            previous_bottom = y + h  # Update the bottom position for the next word

    # Append the last sentence if available
    if current_sentence:
        filtered_text.append(" ".join(current_sentence))

    # Display image with bounding boxes
    st.image(image_with_boxes, caption="Image with Detected Sentences", use_container_width=True)

    # Display filtered sentences
    st.text_area("Filtered Extracted Sentences", "\n".join(filtered_text), height=150)
