import argparse
import os
import time
from image_extractor import get_images_from_url, get_images_from_pdf
from classifier import MedicalImageClassifier

def main():
    """
    Main function to run the image classification pipeline.
    It handles command-line arguments, orchestrates the extraction and
    classification process, and prints the results.
    """
    parser = argparse.ArgumentParser(
        description="Classify images from a URL or PDF as Medical or Non-Medical.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="A website URL to extract images from.")
    group.add_argument("--pdf", help="Path to a local PDF file.")
    
    args = parser.parse_args()

    # --- Step 1: Initialize the Classifier (do this once) ---
    start_time = time.time()
    classifier = MedicalImageClassifier()
    init_time = time.time() - start_time
    print(f"Model loaded in {init_time:.2f} seconds.\n")

    # --- Step 2: Extract Images ---
    images_data = []
    if args.url:
        print(f"Extracting images from URL: {args.url}")
        images_data = get_images_from_url(args.url)
    elif args.pdf:
        if not os.path.exists(args.pdf):
            print(f"Error: PDF file not found at {args.pdf}")
            return
        print(f"Extracting images from PDF: {args.pdf}")
        images_data = get_images_from_pdf(args.pdf)
    
    if not images_data:
        print("No images were extracted. Exiting.")
        return

    print(f"\nFound {len(images_data)} total images to classify.")
    print("-" * 50)
    
    # --- Step 3: Classify and Print Results ---
    total_classification_time = 0
    medical_count = 0
    non_medical_count = 0

    for i, data in enumerate(images_data):
        image = data["image"]
        source = data["source"]
        
        class_start_time = time.time()
        label, confidence = classifier.classify(image)
        class_end_time = time.time()
        
        duration = class_end_time - class_start_time
        total_classification_time += duration

        if label == "medical":
            medical_count += 1
        else:
            non_medical_count += 1

        print(f"Image {i+1:02d} | Source: {source[:70] + '...' if len(source) > 70 else source}")
        print(f"  -> Prediction: \033[1m{label.upper()}\033[0m (Confidence: {confidence:.2f}%)")
        print(f"  -> Time Taken: {duration:.3f}s\n")

    # --- Step 4: Print Summary ---
    print("-" * 50)
    print("Classification Summary")
    print("-" * 50)
    print(f"Total Images Classified: {len(images_data)}")
    print(f"  - Medical: {medical_count}")
    print(f"  - Non-Medical: {non_medical_count}")
    print(f"Total Classification Time: {total_classification_time:.2f} seconds")
    avg_time = total_classification_time / len(images_data) if images_data else 0
    print(f"Average Time Per Image: {avg_time:.3f} seconds")

if __name__ == "__main__":
    main()