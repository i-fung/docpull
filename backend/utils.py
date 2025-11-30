"""
Utility Functions for Docpull Backend

Common utility functions used across the application.
"""

import math
from typing import List


def compute_cosine_similarity(embedding1: List[float], embedding2: List[float]) -> float:
    """Calculate cosine similarity between two embedding vectors.
    
    Cosine similarity measures the cosine of the angle between two vectors,
    ranging from -1 (opposite) to 1 (identical). Common for comparing embeddings.
    
    Args:
        embedding1: First embedding vector (list of floats)
        embedding2: Second embedding vector (list of floats)
    
    Returns:
        float: Cosine similarity score between 0 and 1
               (0 = completely dissimilar, 1 = identical)
    
    Note:
        Returns 0.0 if either embedding is empty or if vectors have zero magnitude.
        This is a safe fallback to prevent division by zero errors.
    
    Example:
        >>> emb1 = [1.0, 0.0, 0.0]
        >>> emb2 = [1.0, 0.0, 0.0]
        >>> compute_cosine_similarity(emb1, emb2)
        1.0
    """
    # Handle edge cases
    if not embedding1 or not embedding2:
        return 0.0
    
    if len(embedding1) != len(embedding2):
        raise ValueError(f"Embedding dimensions mismatch: {len(embedding1)} vs {len(embedding2)}")
    
    # Calculate dot product
    dot_product = sum(a * b for a, b in zip(embedding1, embedding2))
    
    # Calculate magnitudes (L2 norms)
    magnitude1 = math.sqrt(sum(a * a for a in embedding1))
    magnitude2 = math.sqrt(sum(b * b for b in embedding2))
    
    # Avoid division by zero
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    # Cosine similarity = dot product / (||a|| * ||b||)
    return dot_product / (magnitude1 * magnitude2)
