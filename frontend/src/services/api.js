/**
 * ExamPilot — API Service Layer
 *
 * Centralised HTTP client for backend communication.
 * All endpoints go through the Vite proxy (/api → localhost:8000).
 */

const API_BASE = '/api';

/**
 * Generic fetch wrapper with JSON parsing and error handling.
 */
async function request(endpoint, options = {}) {
  const url = `${API_BASE}${endpoint}`;

  const response = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const errorBody = await response.text().catch(() => 'Unknown error');
    throw new Error(`API ${response.status}: ${errorBody}`);
  }

  return response.json();
}

/**
 * GET /api/health — check backend liveness.
 */
export function getHealth() {
  return request('/health');
}

/**
 * GET /api/ai/status — check LM Studio connectivity and active model.
 */
export function getAIStatus() {
  return request('/ai/status');
}

/**
 * GET /api/ai/models — fetch list of loaded models from LM Studio.
 */
export function getAIModels() {
  return request('/ai/models');
}

/**
 * POST /api/ai/test — send test prompt to LM Studio with optional parameters.
 * @param {string|object} params - prompt string or config object
 */
export function postAITest(params) {
  const payload = typeof params === 'string' ? { prompt: params } : params;
  return request('/ai/test', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export default {
  getHealth,
  getAIStatus,
  getAIModels,
  postAITest,
};
