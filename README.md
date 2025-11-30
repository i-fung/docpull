# Multimodal RAG Document Assistant

A production-ready RAG (Retrieval Augmented Generation) system with multimodal support, threshold-based filtering, and an intuitive web interface.

## Features

### 🎯 Core Capabilities
- **Multimodal Extraction**: Extracts text, tables, and figures from PDFs using Docling
- **Dual Indexing**: Separate BGE (text) and CLIP (image) embeddings for optimal retrieval
- **Threshold Filtering**: User-adjustable similarity threshold to control result relevance
- **Local LLM**: Runs Mistral-7B entirely offline for privacy
- **Smart Deduplication**: Shows each source page only once
- **Auto-Scroll PDF Viewer**: Automatically jumps to relevant pages

### 🖼️ Visual Features
- Individual figure cropping and storage
- Inline image display in chat responses
- Native PDF viewer with page navigation
- Visual progress feedback during processing

### 🎨 User Experience
- Side-by-side layout (PDF viewer + chat)
- Granular progress updates
- Clear "no results" messaging
- Natural image references (by page, not number)

## Tech Stack

**Backend:**
- FastAPI
- LlamaIndex
- Docling (PDF processing)
- CLIP (image embeddings)
- BGE (text embeddings)
- Mistral-7B (local LLM)

**Frontend:**
- Next.js 16
- React
- TailwindCSS
- Lucide Icons

## Setup

### Prerequisites
- Python 3.12+
- Node.js 18+
- 16GB+ RAM (for local LLM)

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Download Mistral-7B model (if not already downloaded)
# Place in /Users/t/models/ or update path in server.py

python server.py
```

### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

## Usage

1. **Upload PDF**: Click "Select PDF" and choose a document
2. **Process**: Click "Process" and wait for completion
3. **Adjust Threshold**: Use the slider (0.0-0.8) to control relevance
4. **Query**: Ask questions about the document
5. **Navigate**: Click source page numbers to jump in PDF viewer

## Configuration

### Similarity Threshold Guide
- **0.0-0.2**: Maximum recall, may include less relevant results
- **0.3-0.5**: Balanced (recommended)
- **0.6+**: High precision, fewer results

### Model Paths
Update in `backend/server.py`:
```python
model_path = "/path/to/mistral-7b-instruct-v0.3.Q4_K_M.gguf"
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Frontend  │────▶│   FastAPI    │────▶│   Docling   │
│   (Next.js) │     │   Backend    │     │             │
└─────────────┘     └──────────────┘     └─────────────┘
                           │
                    ┌──────┴──────┐
                    │             │
              ┌─────▼────┐   ┌───▼────┐
              │Text Index│   │Image   │
              │  (BGE)   │   │ Index  │
              └──────────┘   │(CLIP)  │
                             └────────┘
```

## API Endpoints

### `POST /upload`
Upload and process a PDF document.

**Request:**
- `file`: PDF file (multipart/form-data)

**Response:**
```json
{
  "task_id": "uuid"
}
```

### `GET /tasks/{task_id}`
Check processing status.

**Response:**
```json
{
  "status": "completed",
  "progress": 100,
  "message": "Processing complete",
  "result": {
    "chunks": 125,
    "total_pages": 9
  }
}
```

### `POST /query`
Query the indexed document.

**Request:**
```json
{
  "query": "What is deep learning?",
  "threshold": 0.3
}
```

**Response:**
```json
{
  "answer": "Deep learning is...",
  "sources": [
    {"page_number": 3, "score": 0.65}
  ],
  "images": [
    {"page_number": 3, "image_path": "sample_images/img_1.png"}
  ]
}
```

## File Structure

```
docpull/
├── backend/
│   ├── server.py           # FastAPI application
│   ├── pipeline.py         # Document processing
│   ├── requirements.txt
│   ├── uploads/            # Uploaded PDFs
│   └── venv/
├── frontend/
│   ├── app/
│   │   └── page.tsx       # Main UI
│   ├── package.json
│   └── node_modules/
└── README.md
```

## Troubleshooting

### Server won't start (port 8000 in use)
```bash
lsof -ti:8000 | xargs kill -9
```

### Out of memory during processing
- Reduce LLM context window in `server.py`
- Process smaller documents
- Use a quantized model (Q4_K_M or smaller)

### Images not displaying
- Ensure cropped images are in `uploads/{filename}_images/`
- Check browser console for 404 errors
- Verify `image_path` in API response

## Performance

- **Processing**: ~1-2 sec per page
- **Query**: ~3-5 sec (includes LLM generation)
- **Storage**: ~100KB per cropped image

## License

MIT

## Acknowledgments

- Docling for PDF processing
- LlamaIndex for RAG framework
- Mistral AI for the local LLM model
