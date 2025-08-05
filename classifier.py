import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

class MedicalImageClassifier:
    """
    A classifier that uses OpenAI's CLIP model for zero-shot image classification.
    
    Why this architecture?
    - Encapsulating the model in a class ensures that the large model is loaded from disk
      only once when the object is instantiated. This is crucial for performance.
    - It abstracts the complexity of the model away from the main application logic.
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        """
        Initializes the classifier by loading the CLIP model and processor.
        
        The complex part explained:
        - `CLIPModel`: This is the actual neural network. It has two parts: a vision
          transformer to understand images and a text transformer to understand text.
        - `CLIPProcessor`: This is a helper that formats the inputs (images and text)
          into the exact numerical format (tensors) that the CLIPModel expects.
        - We move the model to a GPU (`.to(device)`) if available, for a massive speedup.
        """
        print("Initializing classifier... This may take a moment to download the model.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        print(f"Classifier initialized on device: {self.device}")

        # These are our "zero-shot" prompts. The more descriptive, the better.
        self.class_prompts = [
            "a medical image of an x-ray, mri, ct scan, ultrasound, or pathology slide",
            "a non-medical photograph of a landscape, person, animal, building, or object"
        ]
        self.class_labels = ["medical", "non-medical"]

    def classify(self, image: Image.Image):
        """
        Classifies a single PIL image.

        The complex part explained:
        1. `processor(...)`: Takes the raw image and our text prompts and prepares them.
           `return_tensors="pt"` creates PyTorch tensors.
        2. `model(**inputs)`: This is the core inference step. The model "looks" at the
           image and "reads" the prompts, then calculates a similarity score between the
           image and each prompt.
        3. `logits_per_image`: These are the raw similarity scores. They are not probabilities.
        4. `softmax`: We apply the softmax function to convert these raw scores into
           probabilities that sum to 1. This gives us a confidence level.
        5. `argmax`: We find the index of the highest probability to determine the final prediction.
        """
        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image object.")

        # Prepare inputs for the model
        inputs = self.processor(
            text=self.class_prompts,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        # Get model outputs
        with torch.no_grad(): # Disable gradient calculation for faster inference
            outputs = self.model(**inputs)
        
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)
        
        # Get the highest probability and its index
        confidence, pred_index = torch.max(probs, 1)
        
        predicted_label = self.class_labels[pred_index.item()]
        confidence_score = confidence.item() * 100

        return predicted_label, confidence_score