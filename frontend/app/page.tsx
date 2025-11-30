'use client';

import React, { useState, useRef, useCallback } from 'react';
import { Upload, Send, FileText, Image as ImageIcon, Loader2 } from 'lucide-react';
import { API_ENDPOINTS, DEFAULT_THRESHOLD, MIN_THRESHOLD, MAX_THRESHOLD, THRESHOLD_STEP, POLL_INTERVAL_MS } from './constants';

interface Source {
  page_number: number;
  bbox: [number, number, number, number];
  path: string;
  score: number;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  images?: { page_number: number; bbox: number[]; path: string; image_path?: string }[];
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [processed, setProcessed] = useState(false);
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [totalPages, setTotalPages] = useState<number>(0);
  const [progress, setProgress] = useState(0);
  const [progressMessage, setProgressMessage] = useState('');
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [threshold, setThreshold] = useState<number>(DEFAULT_THRESHOLD);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const pageRefs = useRef<{ [key: number]: HTMLDivElement | null }>({});

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setProcessed(false);
      setMessages([]);
      setTotalPages(0);
      setProgress(0);
      setProgressMessage('');
    }
  };

  const pollTaskStatus = async (taskId: string) => {
    const pollInterval = setInterval(async () => {
      try {
        const res = await fetch(`http://localhost:8000/tasks/${taskId}`);
        if (!res.ok) throw new Error('Failed to poll task status');

        const task = await res.json();
        setProgress(task.progress);
        setProgressMessage(task.message);

        if (task.status === 'completed') {
          clearInterval(pollInterval);
          setProcessed(true);
          setUploading(false);
          setTotalPages(task.result.total_pages || 0);
          setMessages([{ role: 'assistant', content: `Document "${file?.name}" processed successfully. You can now ask questions about it.` }]);
        } else if (task.status === 'failed') {
          clearInterval(pollInterval);
          setUploading(false);
          alert(`Processing failed: ${task.message}`);
        }
      } catch (error) {
        console.error('Polling error:', error);
        clearInterval(pollInterval);
        setUploading(false);
        alert('Error checking processing status');
      }
    }, 1000);
  };

  const handleUpload = async () => {
    if (!file) return;

    setUploading(true);
    setProgress(0);
    setProgressMessage('Starting upload...');

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) throw new Error('Upload failed');

      const data = await res.json();
      console.log('Upload started, task ID:', data.task_id);

      // Start polling
      pollTaskStatus(data.task_id);

    } catch (error) {
      console.error('Error uploading:', error);
      alert('Failed to upload file');
      setUploading(false);
    }
  };

  const scrollToPage = (pageNumber: number) => {
    setCurrentPage(pageNumber);
  };

  const handleQuery = async () => {
    if (!query.trim() || !processed) return;

    const userMsg = query;
    setQuery('');
    setMessages(prev => [...prev, { role: 'user', content: userMsg }]);
    setLoading(true);

    try {
      const res = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: userMsg, threshold }),
      });

      if (!res.ok) throw new Error('Query failed');

      const data = await res.json();
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
        images: data.images || []
      }]);

      // Automatically scroll to the first source page if available
      if (data.sources && data.sources.length > 0) {
        scrollToPage(data.sources[0].page_number);
      }
    } catch (error) {
      console.error('Error querying:', error);
      setMessages(prev => [...prev, { role: 'assistant', content: 'Sorry, I encountered an error answering your question.' }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-screen bg-gray-900 text-gray-100 font-sans overflow-hidden">
      {/* Left Sidebar: Document Viewer */}
      <div className="w-1/2 border-r border-gray-700 flex flex-col bg-gray-800">
        <div className="p-4 border-b border-gray-700 flex justify-between items-center bg-gray-900">
          <h2 className="text-lg font-semibold flex items-center gap-2">
            <FileText className="w-5 h-5 text-blue-400" />
            {file ? file.name : 'docpull'}
          </h2>
        </div>

        <div className="flex-1 overflow-auto p-4 bg-gray-900 relative">
          {!file ? (
            <div className="h-full flex flex-col items-center justify-center text-gray-500">
              <Upload className="w-12 h-12 mb-2 opacity-50" />
              <p>Upload a PDF to view content</p>
            </div>
          ) : (
            <div className="h-full flex flex-col">
              {file ? (
                <iframe
                  key={currentPage}
                  src={`http://localhost:8000/files/${file.name}#page=${currentPage}`}
                  className="w-full h-full border-none"
                  title="PDF Viewer"
                />
              ) : (
                <div className="flex flex-col items-center justify-center h-full text-gray-400">
                  <p>Upload a PDF to view content</p>
                </div>
              )}
            </div>
          )}
        </div>

      </div>
      {/* Right Sidebar: Chat Interface */}
      <div className="w-1/2 flex flex-col bg-gray-900">
        {/* Header / Upload */}
        <div className="p-4 border-b border-gray-800 bg-gray-900 flex items-center gap-4">
          <input
            type="file"
            accept=".pdf"
            ref={fileInputRef}
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-2 px-4 py-2 bg-transparent border border-white hover:bg-gray-800 rounded-md transition-colors text-sm font-medium text-white"
          >
            <Upload className="w-4 h-4" />
            Select PDF
          </button>

          {file && !processed && (
            <button
              onClick={handleUpload}
              disabled={uploading}
              className="flex items-center gap-2 px-4 py-2 bg-transparent border border-white hover:bg-gray-800 rounded-md transition-colors text-sm font-medium disabled:opacity-50 disabled:cursor-not-allowed text-white"
            >
              {uploading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Processing...
                </>
              ) : (
                'Process Document'
              )}
            </button>
          )}

          {uploading && (
            <div className="flex-1 ml-4">
              <div className="flex justify-between text-xs mb-1 text-gray-400">
                <span>{progressMessage || 'Processing...'}</span>
                <span>{progress}%</span>
              </div>
              <div className="w-full bg-gray-700 rounded-full h-2">
                <div
                  className="bg-blue-600 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${progress}%` }}
                ></div>
              </div>
            </div>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-auto p-4 space-y-4">
          {messages.length === 0 && (
            <div className="text-center text-gray-500 mt-10">
              <p>Upload a document to start chatting.</p>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div
                className={`max-w-[80%] p-3 rounded-lg ${msg.role === 'user'
                  ? 'bg-blue-600 text-white rounded-br-none'
                  : 'bg-gray-800 text-gray-100 rounded-bl-none border border-gray-700'
                  }`}
              >
                <p className="whitespace-pre-wrap">{msg.content}</p>

                {msg.images && msg.images.length > 0 && (
                  <div className="mt-3 space-y-2">
                    {msg.images.map((image, imgIdx) => (
                      <div key={imgIdx} className="border border-gray-600 rounded overflow-hidden">
                        <img
                          src={image.image_path
                            ? `http://localhost:8000/files/${image.image_path}`
                            : `http://localhost:8000/files/${image.path.replace('.pdf', '')}_pages/page_${image.page_number}.png`
                          }
                          alt={`Image from Page ${image.page_number}`}
                          className="w-full h-auto"
                          onError={(e) => {
                            e.currentTarget.style.display = 'none';
                          }}
                        />
                        <div className="bg-gray-700 px-2 py-1 text-xs text-gray-300">
                          Image from Page {image.page_number}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {msg.sources && msg.sources.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-gray-700/50">
                    <p className="text-xs text-gray-400 mb-1 font-semibold">Sources:</p>
                    <div className="flex flex-wrap gap-2">
                      {msg.sources.map((source, sIdx) => (
                        <button
                          key={sIdx}
                          onClick={() => scrollToPage(source.page_number)}
                          className="text-xs bg-gray-700 hover:bg-gray-600 px-2 py-1 rounded transition-colors text-blue-300 flex items-center gap-1"
                        >
                          <FileText className="w-3 h-3" />
                          Page {source.page_number}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-gray-800 p-3 rounded-lg rounded-bl-none border border-gray-700">
                <Loader2 className="w-5 h-5 animate-spin text-gray-400" />
              </div>
            </div>
          )}
        </div>

        {/* Input */}
        <div className="p-4 border-t border-gray-800 bg-gray-900">
          <div className="mb-2 flex items-center gap-2 text-xs text-gray-400">
            <span>Relevance: {threshold.toFixed(2)}</span>
            <input
              type="range"
              min="0"
              max="0.8"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="w-32 h-1 bg-gray-700 rounded-lg appearance-none cursor-pointer"
            />
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleQuery()}
              placeholder="Ask a question about the document..."
              disabled={!processed || loading}
              className="flex-1 bg-gray-800 border border-gray-700 rounded-md px-4 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50 disabled:cursor-not-allowed"
            />
            <button
              onClick={handleQuery}
              disabled={loading || !query.trim()}
              className="p-2 bg-transparent border border-white hover:bg-gray-800 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed text-white"
            >
              <Send className="w-5 h-5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
