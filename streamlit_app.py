import streamlit as st
from PIL import Image
import tempfile
import os

# Import your existing, well-structured modules
from image_extractor import get_images_from_url, get_images_from_pdf
from classifier import MedicalImageClassifier

# --- Key Performance Optimization: Caching the Model ---
# Streamlit will rerun the script on every interaction.
# @st.cache_resource ensures that the expensive model loading
# only happens ONCE, when the app is first started.
@st.cache_resource
def load_classifier():
    """Loads the classifier model and caches it."""
    st.write("`[INFO]` Loading classification model... This may take a moment.")
    model = MedicalImageClassifier()
    return model

def main():
    # --- Page Configuration ---
    st.set_page_config(
        page_title="Medical Image Classifier",
        page_icon="🩺",
        layout="wide"
    )

    # --- Load the Model ---
    classifier = load_classifier()

    # --- Sidebar for Inputs ---
    st.sidebar.title("👨‍💻 Input Options")
    st.sidebar.markdown(
        "Choose to classify images from a public website URL or a local PDF file."
    )
    
    input_type = st.sidebar.radio(
        "Select your input source:",
        ("Website URL", "Upload PDF File")
    )
    
    url_input = ""
    uploaded_file = None

    if input_type == "Website URL":
        url_input = st.sidebar.text_input(
            "Enter website URL", 
            "https://www.cancer.gov/about-cancer/treatment/types/radiation-therapy"
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Choose a PDF file", 
            type="pdf"
        )

    submit_button = st.sidebar.button("🔬 Extract & Classify")

    # --- Main Panel for Display ---
    st.title("🩺 Medical vs. Non-Medical Image Classifier")
    st.markdown(
        """
        This app uses **OpenAI's CLIP model** for zero-shot classification. 
        It can determine if an image is medical (X-Ray, MRI, etc.) or non-medical 
        without being explicitly trained on these categories.
        """
    )
    st.divider()

    if submit_button:
        images_data = []
        
        # --- Logic to call the correct extractor ---
        if url_input:
            with st.spinner(f"Crawling {url_input} and extracting images..."):
                images_data = get_images_from_url(url_input)
        elif uploaded_file:
            # PyMuPDF works best with file paths. We save the uploaded file
            # to a temporary location to process it.
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_pdf_path = tmp_file.name

            with st.spinner("Extracting images from PDF..."):
                images_data = get_images_from_pdf(temp_pdf_path)
            
            # Clean up the temporary file
            os.unlink(temp_pdf_path)
        else:
            st.warning("Please provide a URL or upload a PDF file.")
            st.stop() # Stop execution if no input

        # --- Displaying Results ---
        if not images_data:
            st.error("No images could be extracted from the source. Please try another one.")
        else:
            st.success(f"✅ Found {len(images_data)} images. Now classifying...")
            
            progress_bar = st.progress(0, text="Classification in progress...")
            
            # Use columns for a neat, grid-like layout
            num_columns = 3 
            cols = st.columns(num_columns)
            
            for i, data in enumerate(images_data):
                image = data["image"]
                source = data["source"]
                
                # Classify the image
                label, confidence = classifier.classify(image)
                
                # Display in the next available column
                col_index = i % num_columns
                with cols[col_index]:
                    # THIS IS THE CORRECTED LINE
                    st.image(image, caption=f"Source: {source[:30]}...", use_container_width=True)
                    
                    if label == "medical":
                        st.error(f"**Prediction: MEDICAL** ({confidence:.1f}%)")
                    else:
                        st.info(f"**Prediction: NON-MEDICAL** ({confidence:.1f}%)")
                    st.divider()

                # Update progress bar
                progress_text = f"Classification in progress... ({i+1}/{len(images_data)})"
                progress_bar.progress((i + 1) / len(images_data), text=progress_text)
            
            progress_bar.empty() # Remove progress bar after completion
            st.balloons()
            st.success("Classification complete!")


if __name__ == "__main__":
    main()