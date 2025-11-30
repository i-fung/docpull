"""
Multimodal Pipeline - Document Processing and Embedding Generation

This module handles PDF document processing using Docling and generates embeddings
for both text and images using separate models for optimal retrieval.

Key Components:
- Docling: PDF extraction (text, tables, images with layout awareness)
- BGE: Text embeddings via sentence-transformers (semantic similarity)
- CLIP: Image embeddings (vision-language model for text-to-image search)

Workflow:
1. Extract document elements (text, tables, pictures) using Docling
2. Save cropped images to disk for frontend display
3. Generate BGE embeddings for text/table chunks
4. Generate CLIP embeddings for image chunks
5. Return structured chunks with embeddings and metadata

Note:
    Embeddings are pre-computed during processing and stored with chunks.
    This avoids re-computing embeddings during query time.
"""

# Standard library
import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

# PDF processing
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, RapidOcrOptions

# Machine learning models
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# We might need a custom class or direct usage of CLIP for images if llama-index-embeddings-clip isn't flexible enough
# For now, we will use a placeholder or standard HF embedding for text descriptions of images if direct image embedding is complex to set up in one go.
# However, the user asked for "multimodal embeddings".


class MultimodalPipeline:
    """Multimodal document processing pipeline.
    
    Handles PDF processing using Docling and generates dual embeddings:
    - BGE (BAAI/bge-small-en-v1.5) for text semantic search
    - CLIP (openai/clip-vit-base-patch32) for image-text similarity
    
    Attributes:
        converter: Docling DocumentConverter for PDF extraction
        text_embed_model: HuggingFaceEmbedding for text chunks
        clip_model: CLIP vision-language model for images
        clip_processor: CLIP tokenizer/preprocessor
        device: Compute device (mps/cpu)
    """
    
    def __init__(self):
        """Initialize all models and converters.
        
        Sets up:
        1. Docling converter with OCR and table structure detection
        2. BGE text embedding model (384-dim vectors)
        3. CLIP model and processor (512-dim image/text vectors)
        
        Uses MPS (Metal Performance Shaders) on M1/M2 Macs if available,
        otherwise falls back to CPU.
        """
        print("Initializing Docling Converter...")
        # Configure Docling options
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
        pipeline_options.generate_page_images = True # Needed to extract images/crops
        
        # Configure OCR to use RapidOCR (supports Chinese by default)
        pipeline_options.ocr_options = RapidOcrOptions()

        self.converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )

        print("Initializing Embedding Models...")
        # Text Embedding
        self.text_embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
            device="mps" if torch.backends.mps.is_available() else "cpu"
        )

        # Image Embedding (CLIP)
        self.clip_model_name = "openai/clip-vit-base-patch32"
        self.clip_model = CLIPModel.from_pretrained(self.clip_model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
        
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.clip_model.to(self.device)

    def get_clip_text_embedding(self, text: str) -> List[float]:
        """Generate CLIP text embedding for a query string.
        
        Converts text to a 512-dim vector in CLIP's joint vision-language space.
        This enables text-to-image similarity search.
        
        Args:
            text: Query string (e.g., "diagram showing neural network architecture")
        
        Returns:
            List of 512 floats representing the text in CLIP's embedding space
        
        Note:
            Text embeddings from this method can be compared against image embeddings
            from CLIP to find visually relevant images based on text descriptions.
        """
        inputs = self.clip_processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
        return text_features.squeeze().cpu().tolist()

    def process_document(self, file_path: str, progress_callback=None) -> Dict[str, Any]:
        """Process PDF document and generate embeddings.
        
        Main processing pipeline:
        1. Convert PDF using Docling (extracts text, tables, images)
        2. Save each page as PNG for frontend PDF viewer
        3. Save cropped images for inline display
        4. Generate BGE embeddings for text/table chunks
        5. Generate CLIP embeddings for image chunks
        6. Return structured chunks with metadata and pre-computed embeddings
        
        Args:
            file_path: Path to PDF file
            progress_callback: Optional callback(progress: int, message: str) for status updates
        
        Returns:
            Dict with keys:
                - chunks: List[Dict] with type, content, metadata, embedding
                - total_pages: int
        
        Side Effects:
            - Creates {filename}_pages/ directory with page PNGs
            - Creates {filename}_images/ directory with cropped figures
        
        Example chunk structure:
            {
                "type": "text" | "table" | "image",
                "content": str,  # Text content or "[Image 1]" placeholder
                "metadata": {"page_number": int, "bbox": tuple, "image_path": str},
                "embedding": List[float]  # BGE or CLIP embedding
            }
        """
        if progress_callback:
            progress_callback(10, "Starting document conversion...")

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"Converting document: {file_path}")
        # 1. Convert/Parse
        doc_result = self.converter.convert(path)
        doc = doc_result.document
        
        if progress_callback:
            progress_callback(40, "Document conversion complete. Extracting content...")

        # 2. Extract Chunks & Metadata
        chunks = []

        # Iterate over main text items
        for item, level in doc.iterate_items():
            
            # Check if item has text attribute
            if not hasattr(item, "text"):
                continue
                
            # Skip empty chunks
            if not item.text.strip():
                continue

            chunk_data = {
                "type": "text",
                "content": item.text,
                "metadata": {
                    "page_number": item.prov[0].page_no if item.prov else None,
                    "bbox": item.prov[0].bbox.as_tuple() if item.prov else None,
                    "path": str(path.name)
                }
            }
            
            # Generate Text Embedding
            chunk_data["embedding"] = self.text_embed_model.get_text_embedding(item.text)
            chunks.append(chunk_data)

        # Handle Tables
        for table in doc.tables:
            # Table content as markdown or html
            table_text = table.export_to_markdown(doc=doc)
            chunk_data = {
                "type": "table",
                "content": table_text,
                "metadata": {
                    "page_number": table.prov[0].page_no if table.prov else None,
                    "bbox": table.prov[0].bbox.as_tuple() if table.prov else None,
                    "path": str(path.name)
                }
            }
            # Embed table text representation
            chunk_data["embedding"] = self.text_embed_model.get_text_embedding(table_text)
            chunks.append(chunk_data)
            
        if progress_callback:
            progress_callback(60, "Content extracted. Processing images...")

        # Handle Images (Docling extracts figures/images)
        print(f"DEBUG: Found {len(doc.pictures)} pictures")
        
        # Create directory for cropped images
        crops_dir = path.parent / f"{path.stem}_images"
        crops_dir.mkdir(exist_ok=True)
        
        for i, picture in enumerate(doc.pictures):
            try:
                # Get image from the picture object
                image_obj = picture.get_image(doc)
                
                if image_obj:
                    # Save cropped image
                    image_filename = f"img_{i}.png"
                    image_path = crops_dir / image_filename
                    image_obj.save(image_path, format="PNG")
                    
                    # Generate Image Embedding
                    inputs = self.clip_processor(images=image_obj, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        image_features = self.clip_model.get_image_features(**inputs)
                    
                    chunk_data = {
                        "type": "image",
                        "content": f"[Image {i}]", # Placeholder text
                        "metadata": {
                            "page_number": picture.prov[0].page_no if picture.prov else None,
                            "bbox": picture.prov[0].bbox.as_tuple() if picture.prov else None,
                            "path": str(path.name),
                            "image_path": str(Path(crops_dir.name) / image_filename) # Relative path for frontend
                        },
                        "embedding": image_features.squeeze().cpu().tolist() # Multimodal embedding
                    }
                    chunks.append(chunk_data)
                    print(f"Successfully processed and saved image {i}")
                else:
                    print(f"Warning: No image object found for picture {i}")
            except Exception as e:
                print(f"Warning: Could not process image {i}: {e}")
                import traceback
                traceback.print_exc()
                
        if progress_callback:
            progress_callback(80, "Images processed. Saving page previews...")

        # Save Page Images
        images_dir = path.parent / f"{path.stem}_pages"
        images_dir.mkdir(exist_ok=True)
        
        print(f"Saving page images to {images_dir}...")
        for page_no, page in doc.pages.items():
            print(f"DEBUG: Page {page_no} has image: {page.image is not None}")
            if page.image and hasattr(page.image, 'pil_image'):
                image_path = images_dir / f"page_{page_no}.png"
                with open(image_path, "wb") as f:
                    page.image.pil_image.save(f, format="PNG")
            elif page.image:
                 # Fallback if it is already a PIL image (just in case)
                 try:
                    image_path = images_dir / f"page_{page_no}.png"
                    with open(image_path, "wb") as f:
                        page.image.save(f, format="PNG")
                 except:
                     print(f"Warning: Could not save image for page {page_no}")
        
        if progress_callback:
            progress_callback(90, "Finalizing...")

        return {
            "file": str(path),
            "chunks": chunks,
            "total_chunks": len(chunks),
            "images_dir": str(images_dir.name),
            "total_pages": len(doc.pages)
        }

if __name__ == "__main__":
    # Simple test if run directly
    pass
