"""
Image-based example: Zero-shot classification of scientific images from HuggingFace.

This example uses the 'beans' dataset - a plant pathology dataset with images of 
bean leaves showing healthy and diseased specimens. We use zero-shot classification
to identify the scientific characteristics without any training.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Union
from pydantic import BaseModel, Field
from datasets import load_dataset
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from streamingclassifier import LLMStreamingClassifier, LiteLLMAnalyzer, create_message_content


# Define the output model for image classification
class PlantImageClassification(BaseModel):
    index: int = Field(description="Index of the image in the batch")
    scientific_domain: str = Field(description="Scientific domain")
    image_type: str = Field(description="Type of image (e.g., microscopy, photograph, diagram)")
    health_status: str = Field(description="Health status observed")
    visual_features: str = Field(description="Key visual features observed")
    is_relevant: bool = Field(default=True, description="Whether this is a valid scientific image")


def generate_classification_prompt(
    images: List[Union[Dict, Image.Image]],
    indices: List[int],
    languages: Optional[List[str]] = None
) -> List[Dict]:
    """Generate a multimodal prompt for classifying plant images."""
    
    text_content = (
        "You are a plant pathology expert analyzing leaf images. For each image, identify:\n"
        "1. scientific_domain: The scientific field\n"
        "2. image_type: Type of image (photograph, microscopy, etc.)\n"
        "3. health_status: 'healthy' OR 'diseased' - look carefully for spots, discoloration, lesions, or damage\n"
        "4. visual_features: Key characteristics (color, spots, lesions, damage patterns)\n\n"
        "IMPORTANT: \n"
        "- Use the EXACT index number shown below for each image\n"
        "- Look carefully for ANY signs of disease (spots, yellowing, lesions, rust, wilting)\n\n"
        "Analyze these plant images:\n\n"
    )
    
    for i, idx in enumerate(indices):
        text_content += f"Index {idx}: (Image follows below)\n"
    
    # Create multimodal content: text followed by images
    content = [{"type": "text", "text": text_content}]
    
    # Add each image
    for img in images:
        if isinstance(img, dict):
            content.append(img)
        else:
            content_item = create_message_content(text=None, image=img)
            if isinstance(content_item, list):
                content.extend(content_item)
    
    return content


def main():
    print("\n" + "="*80)
    print("LOADING SCIENTIFIC IMAGES FROM HUGGINGFACE")
    print("="*80 + "\n")
    
    # Load the beans dataset (plant pathology)
    print("Loading 'beans' dataset (plant pathology images)...")
    dataset = load_dataset("beans", split="train")
    
    # Get a subset of images
    num_images = int(os.getenv("NUM_IMAGES", "10"))
    label_names = {0: 'angular_leaf_spot', 1: 'bean_rust', 2: 'healthy'}
    
    images = []
    descriptions = []
    step = max(1, len(dataset) // num_images)
    
    for i in range(0, min(len(dataset), num_images * step), step):
        if len(images) >= num_images:
            break
        item = dataset[i]
        # Resize to balance quality and token usage (low-detail mode = 85 tokens per image)
        img = item['image'].convert('RGB')
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        images.append(img)
        label = item['labels']
        descriptions.append(f"Bean leaf - {label_names[label]}")
    
    print(f"✓ Loaded {len(images)} plant pathology images")
    print(f"✓ Dataset: Beans (Plant Disease Classification)")
    
    # Initialize analyzer with more powerful vision model
    model = os.getenv("MODEL", "gpt-4o")  # gpt-4o has larger context window and better vision
    print(f"\nUsing model: {model}")
    
    analyzer = LiteLLMAnalyzer(model=model, temperature=0.0)
    
    # Create classifier
    classifier = LLMStreamingClassifier(
        inputs=images,
        output_model=PlantImageClassification,
        prompt_generator=generate_classification_prompt,
        llm_analyzer=analyzer,
        batch_size=1,  # Process one image at a time for better accuracy
        concurrency=2,
        category_scheme="update",
        tracked_fields=["scientific_domain", "image_type", "health_status"],
        verbose=True,
        skip_irrelevant=True,
        modality="images"
    )
    
    # Run classification
    print("\n" + "="*80)
    print("ZERO-SHOT CLASSIFICATION OF PLANT PATHOLOGY IMAGES")
    print("="*80 + "\n")
    
    results = classifier.run()
    
    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80 + "\n")
    
    for i, result in enumerate(results):
        if result:
            print(f"\nImage {i} - {descriptions[i]}:")
            print(f"  Scientific Domain: {result.scientific_domain}")
            print(f"  Image Type: {result.image_type}")
            print(f"  Health Status: {result.health_status}")
            print(f"  Visual Features: {result.visual_features}")
    
    # Display discovered categories
    print("\n" + "="*80)
    print("DISCOVERED CATEGORIES")
    print("="*80 + "\n")
    
    unique_values = classifier._extract_unique_field_values()
    for field, values in unique_values.items():
        print(f"\n{field.upper()}:")
        for value in sorted(values):
            print(f"  - {value}")
    
    print("\n" + "="*80)
    print(f"Successfully classified {len([r for r in results if r])} images")
    print("="*80)


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        print("Error: No API keys found.")
        print("Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY")
        sys.exit(1)
    
    main()
