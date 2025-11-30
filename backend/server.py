"""
Docpull Backend Server - Multimodal RAG API

This FastAPI server provides endpoints for document processing and question-answering
using a multimodal RAG (Retrieval Augmented Generation) approach.

Key Features:
- PDF document upload and processing via Docling
- Dual indexing: BGE embeddings for text, CLIP embeddings for images
- Threshold-based relevance filtering
- Local LLM integration (Mistral-7B via llama-cpp-python)
- Progress tracking for long-running document processing tasks

Architecture:
- Text chunks -> BGE embedding -> Text VectorStoreIndex
- Image chunks -> CLIP embedding -> Image VectorStoreIndex
- Query -> Dual retrieval (text + image) -> LLM generation with context
"""

# Standard library imports
import os
import json
import shutil
import re
import logging
from typing import List, Optional, Dict
from pathlib import Path
import uuid
import time

# Third-party web framework
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

# LlamaIndex and ML imports
from llama_index.core import VectorStoreIndex, Document, Settings, QueryBundle
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.core.base.llms.types import ChatMessage

# Local imports
from pipeline import MultimodalPipeline
from utils import compute_cosine_similarity

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS - Configure for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # Next.js dev server
        "http://127.0.0.1:3000",
        # Add production origins here
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Mount static files for serving PDFs and images
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")

# Constants - Security and validation
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB - Prevent DoS via large uploads
ALLOWED_EXTENSIONS = {".pdf"}  # Only PDF files supported

# Global state - In-memory storage (use Redis/DB for production)
# NOTE: These globals are reset on server restart. For production, use persistent storage.
pipeline = None  # MultimodalPipeline instance (Docling + CLIP + BGE)
text_index = None  # VectorStoreIndex for text chunks (BGE embeddings)
image_index = None  # VectorStoreIndex for image chunks (CLIP embeddings)
processed_chunks = []  # Raw chunks from pipeline (text, tables, images)

# Task storage - Tracks background processing jobs
# Key: task_id (UUID), Value: {status, progress, message, result}
tasks: Dict[str, Dict] = {}

# ============================================================================
# Pydantic Models - Request/Response schemas for API validation
# ============================================================================

class TaskResponse(BaseModel):
    """Response model for task status queries.
    
    Attributes:
        task_id: Unique identifier for the background task
        status: One of 'pending', 'processing', 'completed', 'failed'
        progress: Percentage complete (0-100)
        message: User-friendly status message
        result: Processing result (chunks count, pages) when complete
    """
    task_id: str
    status: str
    progress: int
    message: str
    result: Optional[Dict] = None

class QueryRequest(BaseModel):
    """Request model for document querying.
    
    Attributes:
        query: Natural language question about the document
        threshold: Minimum similarity score for retrieval (0.0-1.0)
                   Higher = more strict filtering, fewer results
    """
    query: str
    threshold: Optional[float] = 0.0

class QueryResponse(BaseModel):
    """Response model for query results.
    
    Attributes:
        answer: LLM-generated answer based on retrieved context
        sources: List of page references with scores
        images: List of relevant images with paths and metadata
    """
    answer: str
    sources: List[dict]
    images: List[dict] = []

# ============================================================================
# Background Task Functions
# ============================================================================

def process_document_task(task_id: str, file_path: Path):
    """Process uploaded PDF document in background.
    
    This function runs as a FastAPI background task to handle document processing
    without blocking the API response. It performs the following steps:
    
    1. Extract text, tables, and images using Docling
    2. Generate BGE embeddings for text chunks
    3. Generate CLIP embeddings for image chunks
    4. Create separate VectorStoreIndex instances for text and images
    5. Update task status throughout with progress callbacks
    
    Args:
        task_id: Unique identifier for tracking this processing job
        file_path: Path to the uploaded PDF file
    
    Side Effects:
        - Updates global variables: text_index, image_index, processed_chunks
        - Updates tasks dictionary with progress and status
        - Creates cropped images in uploads/{filename}_images/
    
    Note:
        Uses global state for simplicity. For production, use a task queue
        (Celery, RQ) and persistent storage (Redis, PostgreSQL).
    """
    global text_index, image_index, processed_chunks
    
    try:
        tasks[task_id]["status"] = "processing"
        tasks[task_id]["message"] = "Starting processing..."
        
        def progress_callback(progress: int, message: str):
            tasks[task_id]["progress"] = progress
            tasks[task_id]["message"] = message
            
        result = pipeline.process_document(str(file_path), progress_callback=progress_callback)
        processed_chunks = result["chunks"]
        logger.info(f"Processed {len(processed_chunks)} chunks")
        image_count = sum(1 for chunk in processed_chunks if chunk["type"] == "image")
        logger.debug(f"Found {image_count} image chunks")
        
        tasks[task_id]["progress"] = 92
        tasks[task_id]["message"] = "Creating search indices..."
        
        # Create LlamaIndex nodes from processed chunks
        # Separate text/table nodes (BGE embeddings) from image nodes (CLIP embeddings)
        text_nodes = []
        image_nodes = []
        
        for chunk in processed_chunks:
            if chunk["type"] == "text" or chunk["type"] == "table":
                # Text/Table: Already has BGE embedding from pipeline
                node = TextNode(
                    text=chunk["content"],
                    metadata=chunk["metadata"],
                    embedding=chunk["embedding" ]  # BGE embedding
                )
                text_nodes.append(node)
            elif chunk["type"] == "image":
                # Image: Already has CLIP embedding from pipeline
                node = TextNode(
                    text=chunk["content"],  # Placeholder text like "[Image 1]"
                    metadata=chunk["metadata"],  # Contains page_num, bbox, image_path
                    embedding=chunk["embedding"]  # CLIP embedding
                )
                image_nodes.append(node)
            
        # Create separate vector store indices for dual retrieval
        # This enables text-based search (BGE) and image-based search (CLIP) independently
        tasks[task_id]["progress"] = 95
        tasks[task_id]["message"] = "Finalizing indices..."
        text_index = VectorStoreIndex(text_nodes)  # BGE embeddings for semantic text search
        image_index = VectorStoreIndex(image_nodes)  # CLIP embeddings for visual similarity
        
        tasks[task_id]["status"] = "completed"
        tasks[task_id]["progress"] = 100
        tasks[task_id]["message"] = "Processing complete"
        tasks[task_id]["result"] = {
            "chunks": len(processed_chunks),
            "total_pages": result.get("total_pages", 0),
            "text_nodes": len(text_nodes),
            "image_nodes": len(image_nodes)
        }
        
    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}")
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["message"] = str(e)

# ============================================================================
# Application Lifecycle & Utilities
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize application resources on startup.
    
    Performs one-time initialization of:
    - MultimodalPipeline (Docling converter, CLIP, BGE models)
    - LlamaIndex global settings (embed model)
    - Local LLM (Mistral-7B via llama-cpp-python)
    
    Falls back gracefully if LLM fails to load (retrieval-only mode).
    """
    global pipeline
    logger.info("Initializing pipeline...")
    pipeline = MultimodalPipeline()
    
    # Configure LlamaIndex Settings
    logger.info("Configuring LlamaIndex Settings...")
    Settings.embed_model = pipeline.text_embed_model
    
    # Initialize Local LLM (Mistral-7B)
    logger.info("Initializing Local LLM (Mistral-7B)...")
    try:
        model_url = "https://huggingface.co/MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3.Q4_K_M.gguf"
        llm = LlamaCPP(
            model_url=model_url,
            temperature=0.1,
            max_new_tokens=512,
            context_window=4096,
            generate_kwargs={},
            model_kwargs={"n_gpu_layers": -1}, # Use all available GPU layers (MPS)
            verbose=True,
        )
        Settings.llm = llm
        logger.info("Local LLM initialized")
    except Exception as e:
        logger.error(f"Failed to initialize Local LLM: {e}")
        logger.warning("Falling back to MockLLM (retrieval only)")
        Settings.llm = None
    
    logger.info("Pipeline initialized")


def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent directory traversal attacks.
    
    Removes any path separators and replaces spaces with underscores.
    
    Args:
        filename: Original filename from upload
    
    Returns:
        Sanitized filename safe for filesystem storage
    
    Example:
        "../../../etc/passwd" -> "..........etcpasswd"
        "my file.pdf" -> "my_file.pdf"
    """
    # Remove directory separators and other dangerous characters
    filename = os.path.basename(filename)
    # Remove any non-alphanumeric characters except dot, hyphen, underscore
    filename = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)
    return filename

# ============================================================================
# API Endpoints
# ============================================================================

@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload and process a PDF document.
    
    This endpoint accepts a PDF file, validates it, and initiates background processing.
    Returns immediately with a task_id for status tracking.
    
    Args:
        background_tasks: FastAPI BackgroundTasks for async processing
        file: Uploaded PDF file (multipart/form-data)
    
    Returns:
        dict: {"task_id": str} - UUID for tracking processing status
    
    Raises:
        HTTPException 400: Invalid file extension
        HTTPException 413: File exceeds MAX_FILE_SIZE
        HTTPException 500: Processing error
    
    Example:
        curl -X POST http://localhost:8000/upload -F "file=@document.pdf"
    """
    
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
            
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Only PDF files are allowed."
            )
        
        # Sanitize filename to prevent path traversal
        safe_filename = sanitize_filename(file.filename)
        if not safe_filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        
        file_path = UPLOAD_DIR / safe_filename
        
        # Check file size
        file_size = 0
        with open(file_path, "wb") as buffer:
            while chunk := await file.read(8192):
                file_size += len(chunk)
                if file_size > MAX_FILE_SIZE:
                    buffer.close()
                    file_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)}MB"
                    )
                buffer.write(chunk)
            
        # Create task
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "task_id": task_id,
            "status": "pending",
            "progress": 0,
            "message": "Queued for processing",
            "result": None
        }
        
        # Start background task
        background_tasks.add_task(process_document_task, task_id, file_path)
        
        return {"task_id": task_id}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing file: {e}")
        raise HTTPException(status_code=500, detail="Failed to process document")

@app.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task_status(task_id: str):
    """Get processing status for a background task.
    
    Poll this endpoint to track document processing progress.
    
    Args:
        task_id: UUID returned from /upload endpoint
    
    Returns:
        TaskResponse: Current status, progress (0-100), message, and result
    
    Raises:
        HTTPException 404: Task ID not found
    
    Example:
        curl http://localhost:8000/tasks/abc-123-def
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return tasks[task_id]

@app.post("/query", response_model=QueryResponse)
async def query_index(request: QueryRequest):
    """Query the indexed document using multimodal RAG.
    
    Performs dual retrieval (text via BGE + images via CLIP) and filters results
    by similarity threshold. Generates an answer using the local LLM with retrieved context.
    
    Workflow:
    1. Retrieve top-k text chunks using BGE embeddings
    2. Filter by similarity threshold
    3. Retrieve top-k images using CLIP embeddings (text-to-image search)
    4. Filter by similarity threshold
    5. Check for nearby images on retrieved pages (also filtered by threshold)
    6. Construct context from text + images
    7. Generate answer using Mistral-7B LLM
    8. Return answer, deduplicated sources, and relevant images
    
    Args:
        request: QueryRequest with query text and optional threshold (0.0-1.0)
    
    Returns:
        QueryResponse: LLM answer, source pages (deduplicated), and image paths
    
    Raises:
        HTTPException 400: No index found or invalid query
        HTTPException 500: Processing error
    
    Example:
        curl -X POST  http://localhost:8000/query \\
          -H "Content-Type: application/json" \\
          -d '{"query":"What is deep learning?","threshold":0.7}'
    """
    global text_index, image_index
    
    if not text_index:
        raise HTTPException(status_code=400, detail="No index found. Please upload a file first.")
    
    # Validate query length
    if not request.query or len(request.query.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    if len(request.query) > 1000:
        raise HTTPException(status_code=400, detail="Query too long. Maximum 1000 characters.")
    
    try:
        # 1. Retrieve relevant text nodes (BGE)
        text_retriever = text_index.as_retriever(similarity_top_k=10) # Retrieve more initially for filtering
        text_nodes = text_retriever.retrieve(request.query)
        
        # Filter by threshold
        if request.threshold > 0:
            text_nodes = [node for node in text_nodes if (node.score or 0) >= request.threshold]
        # No hard limit - let threshold control the number of results
        
        # 2. Retrieve relevant image nodes (CLIP)
        image_nodes = []
        if image_index:
            # Generate CLIP embedding for the query
            query_embedding = pipeline.get_clip_text_embedding(request.query)
            # Search image index using vector search
            image_retriever = image_index.as_retriever(similarity_top_k=5) # Retrieve more initially
            image_nodes = image_retriever.retrieve(QueryBundle(query_str=request.query, embedding=query_embedding))
            
            # Filter by threshold
            if request.threshold > 0:
                image_nodes = [node for node in image_nodes if (node.score or 0) >= request.threshold]
            
            # No hard limit - let threshold control the number of results
        
        # Check if no results found after filtering
        if not text_nodes and not image_nodes:
            return QueryResponse(
                answer="I could not find any relevant information in the document that matches your query. Please try rephrasing your question or lowering the similarity threshold.",
                sources=[],
                images=[]
            )
        
        # 3. Combine Context
        context_str = ""
        retrieved_page_numbers = set()
        retrieved_images = []  # Store image metadata for response
        
        # Add text context
        for node in text_nodes:
            context_str += f"Text (Page {node.metadata.get('page_number')}): {node.text}\n\n"
            retrieved_page_numbers.add(node.metadata.get('page_number'))
            
        # Add direct image hits (CLIP)
        if image_nodes:
            context_str += "Directly Relevant Images:\n"
            for node in image_nodes:
                context_str += f"Image (Page {node.metadata.get('page_number')}): {node.text}\n"
                # Add to response images
                retrieved_images.append({
                    "page_number": node.metadata.get("page_number"),
                    "bbox": node.metadata.get("bbox"),
                    "path": node.metadata.get("path"),
                    "image_path": node.metadata.get("image_path")
                })
        
        # Add nearby images (Spatial) - Avoid duplicates
        existing_image_paths = {img.get("image_path") for img in retrieved_images if img.get("image_path")}
        
        # Filter nearby images by similarity threshold
        nearby_images_desc = []
        for chunk in processed_chunks:
            if chunk["type"] == "image" and chunk["metadata"]["page_number"] in retrieved_page_numbers:
                img_path = chunk["metadata"].get("image_path")
                if img_path and img_path not in existing_image_paths:
                    # Check similarity using utility function
                    similarity = compute_cosine_similarity(query_embedding, chunk["embedding"])
                    
                    # Only include if it meets the threshold
                    if similarity >= request.threshold:
                        img_desc = f"Image (Page {chunk['metadata']['page_number']}): {chunk['content']}"
                        nearby_images_desc.append(img_desc)
                        retrieved_images.append({
                            "page_number": chunk["metadata"]["page_number"],
                            "bbox": chunk["metadata"]["bbox"],
                            "path": chunk["metadata"]["path"],
                            "image_path": img_path,
                            "score": similarity # Add score for debugging/sorting
                        })
                        existing_image_paths.add(img_path)
                
        if nearby_images_desc:
            context_str += "\nNearby Images in Context:\n" + "\n".join(nearby_images_desc) + "\n\n"
            
        # 3. Generate Answer
        if Settings.llm:
            print("Generating answer with Local LLM...")
            prompt = (
                "Context information is below.\n"
                "---------------------\n"
                f"{context_str}"
                "---------------------\n"
                "Given the context information and not prior knowledge, answer the query.\n"
                "IMPORTANT: Do NOT refer to visual content as 'Image 1', 'Image 2', 'Figure X', etc.\n"
                "Instead, describe what the visual shows or reference it by page number (e.g., 'the diagram on page 3 shows...').\n"
                f"Query: {request.query}\n"
                "Answer: "
            )
            response_text = Settings.llm.complete(prompt).text
        else:
            response_text = "LLM not initialized. Returning retrieved context only.\n\n" + context_str

        # Deduplicate sources by page number
        seen_pages = set()
        sources = []
        for node in text_nodes:
            page_num = node.metadata.get("page_number")
            if page_num not in seen_pages:
                sources.append({
                    "page_number": page_num,
                    "bbox": node.metadata.get("bbox"),
                    "path": node.metadata.get("path"),
                    "score": node.score or 0
                })
                seen_pages.add(page_num)
            
        return QueryResponse(answer=response_text, sources=sources, images=retrieved_images)
    except Exception as e:
        print(f"Error processing query: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to process query")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
