import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from PIL import Image
from io import BytesIO
from tqdm import tqdm
import os
from PIL import Image
import io

import fitz  # PyMuPDF


# def get_image_from_url(url):
#       """
#     Extracts all images from a given website URL.

#     Why this approach?
#     - `requests` is the standard for making HTTP requests in Python.
#     - `BeautifulSoup` is a robust library for parsing HTML, even if it's messy.
#     - `urljoin` is crucial for correctly handling relative image paths (e.g., "/images/pic.jpg")
#       and converting them to absolute URLs.
#     - It handles potential request errors gracefully.
#     """
#       images = []
#       try:
            
# def get_images_from_pdf(pdf_path):
#         """
#     Extracts all images from a given PDF file.

#     Why this approach?
#     - `PyMuPDF` (fitz) is extremely fast and efficient for PDF parsing in Python.
#     - It directly extracts the raw image bytes without re-rendering the page,
#       which preserves the original image quality and is very fast.
#     """
#         images = []
#         try:
#               doc = fitz.open(pdf_path)
#               print(f"Found {len(doc)} pages in the PDF.")
#               for page_num in tqdm(range(len(doc)), desc="Extracting images"):
#                     page = doc.load_page(page_num)
#                     image_list = page.get_images(full=True)
#                     for imag_index, img_info in enumerate(image_list):
#                           xref = img_info[0]
#                           base_image = doc.extarct_image(xref)
#                           image_bytes = base_image["image"]

#                           pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#                           source_name = f"page {page_num + 1} image {imag_index + 1}"
#                           images.append({"source": source_name, "image": pil_image})
#         except Exception as e:
#               print(f"An error occurred while processing the PDF: {pdf_path}")
#               print(f"Error: {e}")
#               return []
#         return images
def get_images_from_url(url):
    """
    Extracts all images from a given website URL.

    Why this approach?
    - `requests` is the standard for making HTTP requests in Python.
    - `BeautifulSoup` is a robust library for parsing HTML, even if it's messy.
    - `urljoin` is crucial for correctly handling relative image paths (e.g., "/images/pic.jpg")
      and converting them to absolute URLs.
    - It handles potential request errors gracefully.
    """
    images = []
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

        soup = BeautifulSoup(response.text, 'html.parser')
        img_tags = soup.find_all('img')

        print(f"Found {len(img_tags)} image tags. Extracting valid images...")
        for img_tag in tqdm(img_tags, desc="Processing URL Images"):
            img_url = img_tag.get('src')
            if not img_url:
                continue

            # Convert relative URL to absolute URL
            img_url = urljoin(url, img_url)

            # Download the image and open it with Pillow
            try:
                img_response = requests.get(img_url, stream=True, timeout=5)
                if img_response.status_code == 200:
                    image_bytes = img_response.content
                    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    images.append({"source": img_url, "image": pil_image})
            except Exception:
                # Silently ignore images that fail to download or open
                continue
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL {url}: {e}")
        return []
        
    return images

def get_images_from_pdf(pdf_path):
    """
    Extracts all images from a given PDF file.

    Why this approach?
    - `PyMuPDF` (fitz) is extremely fast and efficient for PDF parsing in Python.
    - It directly extracts the raw image bytes without re-rendering the page,
      which preserves the original image quality and is very fast.
    """
    images = []
    try:
        doc = fitz.open(pdf_path)
        print(f"PDF has {len(doc)} pages. Extracting images...")
        for page_num in tqdm(range(len(doc)), desc="Processing PDF Pages"):
            page = doc.load_page(page_num)
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                source_name = f"Page {page_num + 1}, Image {img_index + 1}"
                images.append({"source": source_name, "image": pil_image})
    except Exception as e:
        print(f"Error processing PDF {pdf_path}: {e}")
        return []
        
    return images