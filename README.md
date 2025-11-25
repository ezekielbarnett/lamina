# Lamina

**Zero-shot classification for big data using LLMs**

Classify text, images, and multimodal data at scale using pre-trained LLM knowledge—no training required.

## Installation

```bash
# Using pixi
pixi install

# Or pip
pip install -r requirements.txt
```

Set your API key:
```bash
export OPENAI_API_KEY="sk-..."
# or ANTHROPIC_API_KEY, GEMINI_API_KEY
```

## How It Works

1. **Define your output schema** (Pydantic model)
2. **Write a prompt generator** (function that creates classification prompts)
3. **Create and run the classifier**

## Quick Example: Text Classification

```python
from streamingclassifier import LLMStreamingClassifier, LiteLLMAnalyzer
from pydantic import BaseModel, Field
from typing import List, Optional

# Step 1: Define output schema
class PaperClassification(BaseModel):
    index: int
    primary_field: str = Field(description="Scientific field")
    subfield: str = Field(description="Specific subfield")
    is_relevant: bool = True

# Step 2: Create prompt generator
def generate_prompt(texts: List[str], indices: List[int], languages: Optional[List[str]]) -> str:
    prompt = "Classify each scientific abstract by field and subfield:\n\n"
    for idx, text in zip(indices, texts):
        prompt += f"Index {idx}: {text}\n\n"
    return prompt

# Step 3: Initialize and run
analyzer = LiteLLMAnalyzer(model="gpt-4o-mini")

classifier = LLMStreamingClassifier(
    inputs=["abstract 1", "abstract 2", "abstract 3"],
    output_model=PaperClassification,
    prompt_generator=generate_prompt,
    llm_analyzer=analyzer,
    batch_size=10,
    concurrency=3,
    tracked_fields=["primary_field", "subfield"],
    modality="text"
)

results = classifier.run()
```

## Image Classification Example

```python
from PIL import Image
from datasets import load_dataset

# Step 1: Define schema
class ImageClassification(BaseModel):
    index: int
    category: str
    description: str
    is_relevant: bool = True

# Step 2: Create multimodal prompt generator
def generate_image_prompt(images: List, indices: List[int], languages: Optional[List[str]]) -> List[Dict]:
    from streamingclassifier import create_message_content
    
    text = "Classify each image:\n\n"
    for idx in indices:
        text += f"Index {idx}: (Image follows)\n"
    
    content = [{"type": "text", "text": text}]
    
    for img in images:
        content.extend(create_message_content(text=None, image=img))
    
    return content

# Step 3: Load data and run
dataset = load_dataset("beans", split="train")
images = [dataset[i]['image'] for i in range(10)]

analyzer = LiteLLMAnalyzer(model="gpt-4o")  # Use gpt-4o for images

classifier = LLMStreamingClassifier(
    inputs=images,
    output_model=ImageClassification,
    prompt_generator=generate_image_prompt,
    llm_analyzer=analyzer,
    batch_size=1,
    modality="images"
)

results = classifier.run()
```

## Test Examples

Two complete working examples with real HuggingFace datasets:

### Text: Scientific Paper Classification
```bash
python examples/text_classification.py
```
Classifies 10 scientific abstracts by field, subfield, and research type.
- Dataset: Custom scientific abstracts
- Model: gpt-4o-mini
- Time: ~4 seconds

### Images: Plant Disease Classification  
```bash
python examples/image_classification.py
```
Classifies bean leaf images as healthy or diseased.
- Dataset: HuggingFace `beans` (plant pathology)
- Model: gpt-4o
- Accuracy: ~75% zero-shot

## Configuration

```python
LLMStreamingClassifier(
    inputs=data,                    # List[str], List[Image], or List[Dict]
    output_model=MyModel,           # Pydantic model
    prompt_generator=my_fn,         # Callable that generates prompts
    llm_analyzer=analyzer,          # LiteLLMAnalyzer instance
    
    batch_size=30,                  # Items per batch
    concurrency=5,                  # Concurrent API calls
    category_scheme="update",       # "update" (discover) or "fixed" (predefined)
    tracked_fields=["category"],    # Fields to track across batches
    modality="text",                # "text", "images", or "multimodal"
    verbose=True                    # Show progress
)
```

## Category Schemes

**Dynamic Categories (`category_scheme="update"`)**: The system discovers and learns categories as it processes data. Perfect for exploratory analysis where you don't know the categories upfront.

```python
classifier = LLMStreamingClassifier(
    category_scheme="update",       # Discovers categories dynamically
    tracked_fields=["category", "subcategory"],
    ...
)
# As it processes: paper 1 → "physics", paper 2 → "biology", paper 3 → "chemistry"
# It learns and suggests these categories for subsequent batches
```

**Fixed Categories (`category_scheme="fixed"`)**: Restrict classification to predefined categories. Use when you have a controlled vocabulary or taxonomy.

```python
classifier = LLMStreamingClassifier(
    category_scheme="fixed",
    initial_categories=[
        {"category": "physics", "subcategory": "quantum"},
        {"category": "biology", "subcategory": "genetics"},
        {"category": "chemistry", "subcategory": "organic"},
    ],
    tracked_fields=["category", "subcategory"],
    ...
)
# Model must choose from these categories only
```

## Supported Models

```python
# OpenAI
LiteLLMAnalyzer(model="gpt-4o-mini")      # Fast, cheap
LiteLLMAnalyzer(model="gpt-4o")           # Best for images

# Anthropic  
LiteLLMAnalyzer(model="claude-3-5-sonnet-20241022")

# Google
LiteLLMAnalyzer(model="gemini/gemini-2.0-flash-exp")
```

See [LiteLLM docs](https://docs.litellm.ai/docs/providers) for 100+ more models.

## Key Features

- **No Training Required**: Uses pre-trained LLM knowledge
- **Universal Models**: Works with any LLM via LiteLLM
- **Multimodal**: Text, images, or combined
- **Streaming**: Efficient batch processing with concurrency
- **Dynamic Categories**: Auto-discover or use fixed categories
- **Type-Safe**: Structured output with Pydantic

## TODO / Roadmap

- **Comprehensive Benchmarking**: Systematic evaluation across diverse scientific domains:
  - Scientific images (microscopy, medical imaging, astronomy)
  - Satellite/remote sensing imagery
  - Charts and data visualizations
  - Spectroscopy data
  - Structured information extraction from documents

- **Prompt Optimization**: Automated prompt tuning and learning (DSPy-style but better)
  - Learn optimal prompts from classification results
  - Iterative refinement based on feedback
  - Domain-specific prompt templates

- **Few-Shot Examples**: Support for in-context learning
  - Provide example classifications in prompts
  - Particularly important for complex image classification
  - Dynamic example selection based on similarity

- **Complex Visual Analysis**: Enhanced image understanding
  - Grid-based layouts and multi-panel figures
  - Complex visualizations with multiple subplots
  - Structured information extraction from visual data
  - Spatial relationship understanding

## License

MIT

---

Built with [LiteLLM](https://github.com/BerriAI/litellm) • [Pydantic](https://github.com/pydantic/pydantic) • [HuggingFace Datasets](https://github.com/huggingface/datasets)
