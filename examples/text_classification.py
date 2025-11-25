"""
Text-based example: Zero-shot classification of scientific paper abstracts.

This example demonstrates using the LLM streaming classifier to categorize
scientific abstracts from the arXiv dataset into research domains using only
the pre-trained knowledge of the LLM (zero-shot classification).
"""

import os
import sys
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from streamingclassifier import LLMStreamingClassifier, LiteLLMAnalyzer


# Define the output model for classification
class PaperClassification(BaseModel):
    index: int = Field(description="Index of the paper in the batch")
    primary_field: str = Field(description="Primary scientific field (e.g., physics, biology, computer science)")
    subfield: str = Field(description="More specific subfield")
    research_type: str = Field(description="Type of research (theoretical, experimental, applied, review)")
    is_relevant: bool = Field(default=True, description="Whether this is a valid scientific paper")


# Sample scientific abstracts (from various domains)
SAMPLE_ABSTRACTS = [
    # Physics
    "We present a comprehensive study of quantum entanglement in multi-partite systems. "
    "Using novel tensor network techniques, we demonstrate that entanglement entropy scales "
    "logarithmically with system size in one-dimensional critical systems. Our results provide "
    "new insights into the area law of entanglement and its violations.",
    
    # Biology - Genetics
    "CRISPR-Cas9 mediated genome editing has revolutionized molecular biology. Here, we report "
    "a new variant of Cas9 with enhanced specificity and reduced off-target effects. Through "
    "extensive in vitro and in vivo experiments, we show that this variant achieves 99.8% "
    "on-target efficiency while minimizing unintended genomic modifications.",
    
    # Computer Science - AI
    "Large language models have shown remarkable capabilities in natural language understanding. "
    "We introduce a novel attention mechanism that reduces computational complexity from O(n²) "
    "to O(n log n) while maintaining comparable performance on standard benchmarks. Our approach "
    "enables processing of sequences up to 1 million tokens on consumer hardware.",
    
    # Chemistry
    "We report the synthesis and characterization of a new family of metal-organic frameworks "
    "(MOFs) with unprecedented CO2 capture capacity. X-ray crystallography reveals a unique "
    "porous structure with surface area exceeding 7000 m²/g. Gas adsorption studies demonstrate "
    "selective CO2 uptake at ambient conditions, making these materials promising for carbon capture.",
    
    # Medicine
    "Phase III clinical trial results demonstrate that our novel immunotherapy combination "
    "significantly improves overall survival in metastatic melanoma patients. The treatment "
    "regimen showed a 40% reduction in mortality risk compared to standard care, with manageable "
    "adverse effects. These findings support regulatory approval for this therapeutic approach.",
    
    # Astronomy
    "Analysis of James Webb Space Telescope data reveals previously undetected exoplanet "
    "atmospheres with biosignature gases. Spectroscopic observations show strong methane and "
    "oxygen absorption features in a temperate super-Earth orbiting a K-type star. These "
    "findings warrant further investigation as potential indicators of biological activity.",
    
    # Neuroscience
    "Using high-density electrophysiology and optogenetics, we mapped the neural circuits "
    "underlying spatial memory consolidation during sleep. Our results show that hippocampal "
    "replay events coordinate with prefrontal cortex activity, facilitating long-term memory "
    "formation. This mechanism may be disrupted in neurodegenerative diseases.",
    
    # Materials Science
    "We demonstrate room-temperature superconductivity in a hydrogen-rich compound at near-ambient "
    "pressures. Resistivity measurements show zero resistance below 21°C, and magnetic "
    "susceptibility confirms the Meissner effect. This breakthrough could enable practical "
    "applications of superconducting technologies.",
    
    # Environmental Science
    "Global climate modeling with increased resolution reveals accelerated Arctic warming patterns. "
    "Our simulations predict ice-free summers in the Arctic Ocean by 2045 under current emission "
    "trajectories. Regional feedback mechanisms amplify warming by 2.5x compared to global averages, "
    "with significant implications for sea-level rise.",
    
    # Mathematics
    "We prove a longstanding conjecture in algebraic topology concerning the homotopy groups "
    "of spheres. Our approach combines techniques from spectral sequences and motivic homotopy "
    "theory. The proof resolves several related open problems and establishes new connections "
    "between different areas of mathematics.",
]


def generate_classification_prompt(
    abstracts: List[str],
    indices: List[int],
    languages: Optional[List[str]] = None
) -> str:
    """Generate a prompt for classifying scientific abstracts."""
    
    prompt = (
        "You are a scientific domain expert tasked with classifying research paper abstracts.\n\n"
        "For each abstract below, identify:\n"
        "1. primary_field: The main scientific discipline\n"
        "2. subfield: A more specific area within that field\n"
        "3. research_type: Whether it's theoretical, experimental, applied, or a review\n\n"
        "Classify the following abstracts:\n\n"
    )
    
    for i, (idx, abstract) in enumerate(zip(indices, abstracts)):
        prompt += f"[{idx}] {abstract}\n\n"
    
    return prompt


def main():
    # Initialize the LiteLLM analyzer
    # You can use any model supported by LiteLLM:
    # - "gpt-4o-mini" (OpenAI)
    # - "claude-3-5-sonnet-20241022" (Anthropic)
    # - "gemini/gemini-2.0-flash-exp" (Google)
    
    model = os.getenv("MODEL", "gpt-4o-mini")
    print(f"Using model: {model}")
    
    analyzer = LiteLLMAnalyzer(
        model=model,
        temperature=0.0
    )
    
    # Create the streaming classifier
    classifier = LLMStreamingClassifier(
        inputs=SAMPLE_ABSTRACTS,
        output_model=PaperClassification,
        prompt_generator=generate_classification_prompt,
        llm_analyzer=analyzer,
        batch_size=5,  # Process 5 papers at a time
        concurrency=2,  # 2 concurrent API calls
        category_scheme="update",  # Dynamically discover categories
        tracked_fields=["primary_field", "subfield", "research_type"],
        verbose=True,
        skip_irrelevant=True,
        modality="text"
    )
    
    # Run the classification
    print("\n" + "="*80)
    print("ZERO-SHOT CLASSIFICATION OF SCIENTIFIC ABSTRACTS")
    print("="*80 + "\n")
    
    results = classifier.run()
    
    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80 + "\n")
    
    for i, result in enumerate(results):
        if result:
            print(f"\nPaper {i}:")
            print(f"  Primary Field: {result.primary_field}")
            print(f"  Subfield: {result.subfield}")
            print(f"  Research Type: {result.research_type}")
            print(f"  Abstract: {SAMPLE_ABSTRACTS[i][:100]}...")
    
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
    print(f"Successfully classified {len([r for r in results if r])} papers")
    print("="*80)


if __name__ == "__main__":
    # Check for API keys
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        print("Warning: No API keys found. Please set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY")
        print("You can also set MODEL environment variable to specify which model to use")
        sys.exit(1)
    
    main()

