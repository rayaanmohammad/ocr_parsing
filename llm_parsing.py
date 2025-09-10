import cv2
from PIL import Image, ImageDraw, ImageEnhance
import easyocr
import numpy as np
import time
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Initialize EasyOCR Reader with GPU
use_gpu_for_easyocr = torch.cuda.is_available()
reader = easyocr.Reader(['en'], gpu=use_gpu_for_easyocr)
print(f"EasyOCR is using GPU: {use_gpu_for_easyocr}")

# Load GPT-2 model and tokenizer
model_name = "gpt2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device for GPT-2: {device}")
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
print(f"Max token limit for GPT-2: {model.config.n_positions}")

def process_image(image_path, confidence_threshold=0.3):
    # Open and preprocess the image
    image = Image.open(image_path)
    grayscale_image = image.convert("L")  # Convert to grayscale
    contrast_enhancer = ImageEnhance.Contrast(grayscale_image)
    enhanced_image = contrast_enhancer.enhance(3.0)  # Enhance contrast

    # Convert to NumPy array for EasyOCR
    image_np = np.array(enhanced_image)

    # Extract text using EasyOCR
    start_time = time.time()
    result = reader.readtext(image_np)
    end_time = time.time()

    print(f"Processing Time: {end_time - start_time:.2f} seconds")

    # Draw bounding boxes on the image
    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)

    filtered_text = []
    current_sentence = []
    previous_y = -10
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

            if abs(y - previous_y) > vertical_gap_threshold:
                if current_sentence:
                    filtered_text.append(" ".join(current_sentence))
                current_sentence = [text]
            else:
                current_sentence.append(text)

            previous_y = y
            vertical_gap_threshold = h // 2

    if current_sentence:
        filtered_text.append(" ".join(current_sentence))

    return image_with_boxes, "\n".join(filtered_text)

def generate_with_gpt2(extracted_text):
    # Use GPT-2 to generate a response or transformation
    input_prompt = f"""
    Please extract the following details from the bill below:

    **Bill Information:**
    - Company Name: (e.g., v&RO HOSPITALITY PVT LTD)
    - GSTIN: (e.g., ZIAAGCV439OMIZL)
    - Bill Number: (e.g., 2314PBSKI23-24)
    - Date: (e.g., 30-05-23)
    - Time: (e.g., 15.19)
    - Table Number: (e.g., 44)
    - User ID: (e.g., SHASHI)

    **Itemized List:**
    For each item, provide:
    - Description
    - Quantity
    - Rate
    - Amount

    **Total:**
    - Total Amount
    - SERC (e.g., 10% of total)
    - State GST (e.g., 2.5%)
    - Central GST (e.g., 2.5%)
    - Round Off
    - Net Amount

    **Text to extract from:**
    {extracted_text}
    """

    inputs = tokenizer.encode(input_prompt, return_tensors="pt").to(device)

    # Generate a response using GPT-2
    output_ids = model.generate(inputs, max_length=1024, num_beams=4, early_stopping=True)
    generated_output = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return generated_output

def main():
    # Input image path
    image_path = "testing/food_bill_3.jpg"
    # Process the image
    image_with_boxes, extracted_text = process_image(image_path)

    # Display the image with detected text
    image_with_boxes_np = np.array(image_with_boxes)
    cv2.imshow("Image with Detected Text", cv2.cvtColor(image_with_boxes_np, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Print extracted text
    print("\nExtracted Text:")
    print(extracted_text)

    # Generate output using GPT-2
    print("\nGenerated Output with GPT-2:")
    generated_content = generate_with_gpt2(extracted_text)
    print(generated_content)

if __name__ == "__main__":
    main()
