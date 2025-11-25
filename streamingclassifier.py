import os
import json
import time
import logging
import argparse
import asyncio
from functools import wraps
from typing import List, Optional, Callable, Any, Union, Dict
from pathlib import Path
import base64
from io import BytesIO

from pydantic import BaseModel, Field
from tqdm import tqdm
from rich import print
from litellm import completion, acompletion
from PIL import Image

# Suppress noisy logs
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)

# --------------------------------------------------
# Utility Functions for Image Handling
# --------------------------------------------------
def encode_image_to_base64(image_input: Union[str, Path, Image.Image]) -> str:
    """
    Convert an image to base64 string for API transmission.
    
    Args:
        image_input: Can be a file path (str/Path) or PIL Image object
    
    Returns:
        Base64 encoded string of the image
    """
    if isinstance(image_input, (str, Path)):
        with open(image_input, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    elif isinstance(image_input, Image.Image):
        buffered = BytesIO()
        # Convert to RGB if needed and save as JPEG with compression
        if image_input.mode != 'RGB':
            image_input = image_input.convert('RGB')
        image_input.save(buffered, format="JPEG", quality=85, optimize=True)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

def create_message_content(text: Optional[str] = None, image: Optional[Union[str, Path, Image.Image]] = None) -> Union[str, List[Dict]]:
    """
    Create message content that can handle text, image, or multimodal inputs.
    
    Args:
        text: Text content
        image: Image input (file path or PIL Image)
    
    Returns:
        Either a string (text-only) or list of content dicts (multimodal)
    """
    if image is None and text:
        return text
    
    content = []
    if text:
        content.append({"type": "text", "text": text})
    
    if image:
        image_base64 = encode_image_to_base64(image)
        # Determine image format
        if isinstance(image, (str, Path)):
            ext = Path(image).suffix.lower()
            mime_type = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.webp': 'image/webp'
            }.get(ext, 'image/jpeg')
        else:
            mime_type = 'image/jpeg'  # Default to JPEG for PIL images (better compression)
        
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{image_base64}",
                "detail": "high"  # Use high-detail for better accuracy (needed for fine details like disease)
            }
        })
    
    return content if content else ""

# --------------------------------------------------
# LiteLLM Analyzer
# --------------------------------------------------
class LiteLLMAnalyzer:
    """
    Generic LLM analyzer using LiteLLM as a universal router.
    Supports text, image, and multimodal inputs.
    """
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, **kwargs):
        """
        Initialize the LiteLLM analyzer.
        
        Args:
            model: Model identifier (e.g., "gpt-4o-mini", "claude-3-5-sonnet-20241022", "gemini/gemini-2.0-flash-exp")
            temperature: Sampling temperature
            **kwargs: Additional arguments to pass to litellm (api_key, api_base, etc.)
        """
        self.model = model
        self.temperature = temperature
        self.extra_kwargs = kwargs

    def _pydantic_to_json_schema(self, pydantic_model: BaseModel) -> dict:
        """Convert Pydantic model to JSON schema for structured output."""
        schema = pydantic_model.model_json_schema()
        
        # Modify schema for OpenAI strict mode requirements
        def fix_schema_for_openai(obj):
            if isinstance(obj, dict):
                # Add additionalProperties: false to all objects
                if obj.get("type") == "object":
                    obj["additionalProperties"] = False
                    # Make all properties required for strict mode
                    if "properties" in obj:
                        obj["required"] = list(obj["properties"].keys())
                
                # Recursively fix nested objects
                for key, value in obj.items():
                    if isinstance(value, dict):
                        fix_schema_for_openai(value)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict):
                                fix_schema_for_openai(item)
            return obj
        
        schema = fix_schema_for_openai(schema)
        
        return {
            "type": "json_schema",
            "json_schema": {
                "name": pydantic_model.__name__,
                "schema": schema,
                "strict": True
            }
        }

    def _normalize_response(self, response_text: str, response_format: BaseModel) -> BaseModel:
        """Parse JSON response and convert to Pydantic model with lowercase normalization."""
        json_response = json.loads(response_text)
        
        # Recursively convert all string values to lowercase
        def lowercase_all(obj):
            if isinstance(obj, dict):
                return {k: lowercase_all(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [lowercase_all(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(lowercase_all(item) for item in obj)
            elif isinstance(obj, str):
                return obj.lower()
            return obj
        
        json_response = lowercase_all(json_response)
        return response_format(**json_response)

    def query_structured(
        self, 
        prompt: Union[str, List[Dict]], 
        response_format: BaseModel,
        max_retries: int = 3,
        retry_delay: int = 5
    ) -> BaseModel:
        """
        Synchronous structured query with retry logic.
        
        Args:
            prompt: Text prompt or list of message content dicts
            response_format: Pydantic model for structured output
            max_retries: Number of retry attempts
            retry_delay: Delay between retries in seconds
        """
        for attempt in range(max_retries):
            try:
                # Prepare messages
                if isinstance(prompt, str):
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant. Please provide all text responses in lowercase."},
                        {"role": "user", "content": prompt}
                    ]
                else:
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant. Please provide all text responses in lowercase."},
                        {"role": "user", "content": prompt}
                    ]
                
                # Call LiteLLM with structured output
                response = completion(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    response_format=self._pydantic_to_json_schema(response_format),
                    **self.extra_kwargs
                )
                
                response_text = response.choices[0].message.content
                return self._normalize_response(response_text, response_format)
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                    raise

    async def query_structured_async(
        self, 
        prompt: Union[str, List[Dict]], 
        response_format: BaseModel,
        max_retries: int = 3,
        retry_delay: int = 5
    ) -> BaseModel:
        """
        Asynchronous structured query with retry logic.
        
        Args:
            prompt: Text prompt or list of message content dicts
            response_format: Pydantic model for structured output
            max_retries: Number of retry attempts
            retry_delay: Delay between retries in seconds
        """
        for attempt in range(max_retries):
            try:
                # Prepare messages
                if isinstance(prompt, str):
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant. Please provide all text responses in lowercase."},
                        {"role": "user", "content": prompt}
                    ]
                else:
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant. Please provide all text responses in lowercase."},
                        {"role": "user", "content": prompt}
                    ]
                
                # Call LiteLLM async with structured output
                response = await acompletion(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    response_format=self._pydantic_to_json_schema(response_format),
                    **self.extra_kwargs
                )
                
                response_text = response.choices[0].message.content
                return self._normalize_response(response_text, response_format)
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                else:
                    print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                    raise

# --------------------------------------------------
# Generic Streaming Classifier
# --------------------------------------------------
class LLMStreamingClassifier:
    def __init__(
        self,
        inputs: List[Union[str, Dict[str, Any]]],
        output_model: BaseModel,
        prompt_generator: Callable[[List[Union[str, Dict]], List[int], Optional[List[str]]], Union[str, List[Dict]]],
        llm_analyzer: LiteLLMAnalyzer,
        languages: Optional[List[str]] = None,
        initial_categories: Optional[List[dict]] = None,
        batch_size: int = 30,
        concurrency: int = 5,
        outpath: Optional[str] = None,
        category_scheme: str = "update",
        tracked_fields: List[str] = ["category"],
        verbose: bool = False,
        skip_irrelevant: bool = True,
        modality: str = "text"
    ):
        """
        Streaming classifier that supports text, image, and multimodal inputs.
        
        Args:
            inputs: List of inputs to classify. Can be:
                    - Text: List[str]
                    - Images: List[str] (file paths) or List[Image.Image]
                    - Multimodal: List[Dict] with 'text' and/or 'image' keys
            output_model: Pydantic model for structured output
            prompt_generator: Function to generate prompts for batches
            llm_analyzer: LiteLLMAnalyzer instance
            languages: Optional language codes for each input
            initial_categories: Initial categories to start with
            batch_size: Number of items per batch
            concurrency: Maximum concurrent API calls
            outpath: Directory to save intermediate results
            category_scheme: "update" (dynamic) or "fixed" (predefined categories)
            tracked_fields: Fields to track for categories
            verbose: Print detailed progress
            skip_irrelevant: Omit non-relevant items from responses
            modality: Input modality - "text", "images", or "multimodal"
        """
        # Store inputs based on modality
        self.modality = modality
        self.inputs = inputs
        
        # For text inputs, convert to lowercase
        if modality == "text":
            self.inputs = [(text.lower() if isinstance(text, str) else text) for text in inputs]
        
        if languages:
            self.languages = [(lang.lower() if isinstance(lang, str) else lang) for lang in languages]
        else:
            self.languages = ["unknown"] * len(inputs)
        
        # Convert initial categories to lowercase
        if initial_categories and category_scheme == "update":
            initial_categories = [
                {k: v.lower() if isinstance(v, str) else v for k, v in cat.items()}
                for cat in initial_categories
            ]
        
        # Rest of initialization
        self.initial_categories = initial_categories
        self.output_model       = output_model
        self.prompt_generator   = prompt_generator
        self.llm_analyzer       = llm_analyzer
        self.batch_size         = batch_size
        self.concurrency        = concurrency
        self.outpath            = outpath
        self.results            = [None] * len(inputs)
        self.category_scheme    = category_scheme
        self.verbose            = verbose
        self.skip_irrelevant    = skip_irrelevant
        self.tracked_fields     = tracked_fields
                
        # Initialize existing_categories as a set
        self.existing_categories = set()
        if initial_categories:
            if not all(all(field in cat for field in self.tracked_fields) for cat in initial_categories):
                raise ValueError(f"Initial categories must contain all tracked fields: {self.tracked_fields}")
            
            def process_category(cat):
                tracked_values = {}
                for k in self.tracked_fields:
                    if k in cat:
                        v = cat[k]
                        if isinstance(v, list):
                            # Sort list for canonical representation, then tuple to be hashable
                            tracked_values[k] = tuple(sorted([str(i).lower() for i in v]))
                        else:
                            tracked_values[k] = str(v).lower()
                return tuple(sorted(tracked_values.items()))

            # Always initialize categories for "fixed" scheme, only track updates for "update" scheme
            if category_scheme == "fixed":
                for cat in initial_categories:
                    self.existing_categories.add(process_category(cat))
                    
            elif category_scheme == "update":
                for cat in initial_categories:
                    processed_cat = process_category(cat)
                    if processed_cat:
                        self.existing_categories.add(processed_cat)

        
        class BatchClassificationResponse(BaseModel):
            items: List[output_model]

        self.batch_response_model = BatchClassificationResponse

    def _extract_unique_field_values(self):
        """Extract unique values for each tracked field from existing categories."""
        field_values = {}
        
        for field_name in self.tracked_fields:
            field_values[field_name] = set()
        
        # Extract all unique values for each field
        for cat_tuple in self.existing_categories:
            cat_dict = dict(cat_tuple)
            for field_name in self.tracked_fields:
                if field_name in cat_dict:
                    value = cat_dict[field_name]
                    if isinstance(value, tuple):  # Handle list fields stored as tuples
                        field_values[field_name].update(value)
                    else:
                        field_values[field_name].add(value)
        
        # Convert sets to sorted lists for display
        return {field: sorted(list(values)) for field, values in field_values.items()}

    async def process_batch_async(self, batch_inputs: List[Union[str, Dict]], batch_indices: List[int], response_format: Callable[..., BaseModel]) -> List[Any]:
        max_retries = 3
        retry_delay = 5  # seconds
        for attempt in range(max_retries):
            try:
                # Generate prompt (base_prompt will already be lowercase from the prompt generator)
                base_prompt = self.prompt_generator(batch_inputs, batch_indices, self.languages)
                
                if self.skip_irrelevant:
                    base_prompt = (
                        f"{base_prompt}\n\n"
                        "important: only include items in your response that are relevant. "
                        "completely omit any non-relevant items from the response."
                    )
                
                if self.category_scheme in ["update", "fixed"] and self.existing_categories:
                    # Extract unique values for each field instead of showing complex combinations
                    unique_field_values = self._extract_unique_field_values()
                    
                    if self.category_scheme == "fixed":
                        field_constraints = []
                        for field_name, values in unique_field_values.items():
                            if values:  # Only show fields that have values
                                field_constraints.append(f"{field_name}: {values}")
                        
                        if field_constraints:
                            constraints_text = "\n".join(field_constraints)
                            prompt = (
                                f"{base_prompt}\n\n"
                                "available values for each field (you must choose from these values only):\n"
                                f"{constraints_text}\n\n"
                                "important: you must only use values from the lists above. "
                                "if an item doesn't fit any available values well, mark it as not relevant (is_relevant=false)."
                            )
                        else:
                            prompt = base_prompt
                            
                    elif self.category_scheme == "update":  # "update" scheme
                        field_suggestions = []
                        for field_name, values in unique_field_values.items():
                            if values:  # Only show fields that have values
                                field_suggestions.append(f"{field_name}: {values}")
                        
                        if field_suggestions:
                            suggestions_text = "\n".join(field_suggestions)
                            prompt = (
                                f"{base_prompt}\n\n"
                                "previously seen values for each field (use these when appropriate):\n"
                                f"{suggestions_text}\n\n"
                                "important: prefer using existing values when appropriate, but you can create new ones if needed."
                            )
                        else:
                            prompt = base_prompt
                    else:
                        prompt = base_prompt
                else:
                    prompt = base_prompt

                response = await self.llm_analyzer.query_structured_async(prompt, self.batch_response_model)
                if self.category_scheme == "update" and hasattr(response, "items"):
                    for item in response.items:
                        tracked_values = {}
                        dump = item.model_dump()
                        for k in self.tracked_fields:
                            if k in dump:
                                v = dump[k]
                                if isinstance(v, list):
                                    # Sort list items for canonical representation, then convert to tuple to be hashable
                                    tracked_values[k] = tuple(sorted([str(i).lower() for i in v]))
                                else:
                                    tracked_values[k] = str(v).lower()
                        
                        if tracked_values:
                            # Sort items of the dict for canonical representation
                            self.existing_categories.add(tuple(sorted(tracked_values.items())))

                if self.verbose:
                    print("\nBatch Results:")
                    for item in response.items:
                        print(f"Index {item.index}: {item.model_dump()}")
                    if self.category_scheme == "update":
                        unique_values = self._extract_unique_field_values()
                        print(f"\nCurrent Unique Values by Field:")
                        for field, values in unique_values.items():
                            print(f"  {field}: {values[:10]}{'...' if len(values) > 10 else ''}")  # Show first 10
                        print("-" * 80)

                # If skip_irrelevant is False, ensure all batch indices have a response
                if not self.skip_irrelevant and hasattr(response, "items"):
                    # Create a mapping of existing responses by index
                    response_map = {item.index: item for item in response.items}
                    
                    # Fill in missing indices with empty responses
                    complete_response = []
                    for idx in batch_indices:
                        if idx in response_map:
                            complete_response.append(response_map[idx])
                        else:
                            # Create a default "not relevant" response for missing indices
                            default_response = self.output_model(
                                index=idx,
                                **{field: "" for field in self.tracked_fields}
                            )
                            if "is_relevant" in self.output_model.model_fields.keys():
                                default_response.is_relevant = False
                            complete_response.append(default_response)
                    return complete_response

                return response.items if hasattr(response, "items") else [response]

            except Exception as e:
                if attempt < max_retries - 1:
                    if self.verbose:
                        print(f"\nError processing batch (attempt {attempt + 1}/{max_retries}): {str(e)}")
                        print(f"Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                    continue
                else:
                    if self.verbose:
                        print(f"\nFailed to process batch after {max_retries} attempts. Skipping batch.")
                        print(f"Final error: {str(e)}")
                    return []  # Simply skip the batch by returning an empty list

    async def run_async(self):
        n = len(self.inputs)
        tasks = []

        semaphore = asyncio.Semaphore(self.concurrency)
        async def process_with_semaphore(batch_inputs, batch_indices):
            async with semaphore:
                batch_results = await self.process_batch_async(batch_inputs, batch_indices, self.output_model)
                
                for res in batch_results:
                    idx = getattr(res, "index", None)
                    if idx is not None and idx < n:
                        self.results[idx] = res
                
                if self.outpath:
                    self.save_intermediate(self.results, self.outpath)
                
                return batch_results

        # Create batches.
        batches = []
        for start in range(0, n, self.batch_size):
            batch_indices = list(range(start, min(start + self.batch_size, n)))
            batch_inputs  = [self.inputs[i] for i in batch_indices]
            batches.append((batch_inputs, batch_indices))

        # Schedule all batches concurrently.
        for batch_inputs, batch_indices in batches:
            tasks.append(asyncio.create_task(process_with_semaphore(batch_inputs, batch_indices)))

        # Use tqdm to show progress.
        for _ in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing Batches"):
            await _
    
    def save_intermediate(self, results, outpath):
        assert outpath is not None, "outpath must be provided"
        os.makedirs(outpath, exist_ok=True)
        
        data         = [r.model_dump() if r is not None else {} for r in results]
        results_path = os.path.join(outpath, "intermediate_results.json")
        with open(results_path, "w") as f:
            json.dump(data, f, indent=2)
        
        logging.info(f"Intermediate results saved to {results_path}")

    def run(self):
        asyncio.run(self.run_async())
        return self.results
