/**
 * Frontend Constants
 * 
 * Centralized configuration values for the docpull frontend application.
 */

// API Configuration
export const API_BASE_URL = 'http://localhost:8000';
export const API_ENDPOINTS = {
    UPLOAD: `${API_BASE_URL}/upload`,
    TASK_STATUS: (taskId: string) => `${API_BASE_URL}/tasks/${taskId}`,
    QUERY: `${API_BASE_URL}/query`,
    FILES: (path: string) => `${API_BASE_URL}/files/${path}`,
} as const;

// UI Configuration
export const DEFAULT_THRESHOLD = 0.7;
export const MIN_THRESHOLD = 0.0;
export const MAX_THRESHOLD = 0.8;
export const THRESHOLD_STEP = 0.05;

// Polling Configuration
export const POLL_INTERVAL_MS = 1000; // 1 second

// Query Configuration
export const MAX_QUERY_LENGTH = 1000;
