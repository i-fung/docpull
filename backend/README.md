# Backend - RAG Document Processing

FastAPI server for document processing and semantic search.

## API Endpoints

### POST /upload
Upload and process a PDF document.

**Request:** multipart/form-data with `file` field

**Response:**
```json
{
  "message": "File processed successfully",
  "chunks": 47,
  "total_pages": 2
}
```

**Errors:**
- 400: Invalid file type or filename
- 413: File too large (>50MB)
- 500: Processing error

### POST /query
Query the indexed document.

**Request:**
```json
{
  "query": "What is the main topic?"
}
```

**Response:**
```json
{
  "answer": "The document discusses...",
  "sources": [
    {
      "page_number": 1,
      "bbox": [x1, y1, x2, y2],
      "path": "document.pdf",
      "score": 0.85
    }
  ]
}
```

**Errors:**
- 400: No index, empty query, or query too long
- 500: Query processing error

### GET /files/{filepath}
Serve uploaded files and page images.

## Configuration

### OCR
- Engine: RapidOCR (ONNX runtime)
- Languages: English, Chinese
- Configurable in `pipeline.py`

### Security
- CORS: localhost:3000 only
- File validation: PDF only, 50MB max
- Input sanitization enabled

## Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
python server.py

# Run with auto-reload
uvicorn server:app --reload
```

## Dependencies

See `requirements.txt` for full list. Key packages:
- docling - Document processing
- llama-index - RAG framework
- fastapi - API server
- onnxruntime - RapidOCR backend
