const BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1").replace(/\/$/, "");
let accessToken = localStorage.getItem("access_token") || "";

export function setTokens(access, refresh) {
  accessToken = access || "";
  if (access) localStorage.setItem("access_token", access);
  if (refresh) localStorage.setItem("refresh_token", refresh);
}
export function clearTokens() {
  accessToken = "";
  localStorage.removeItem("access_token");
  localStorage.removeItem("refresh_token");
}
export function hasToken() { return Boolean(accessToken || localStorage.getItem("access_token")); }

export async function api(path, options = {}) {
  accessToken = accessToken || localStorage.getItem("access_token") || "";
  const headers = { ...(options.body ? { "Content-Type": "application/json" } : {}), ...(options.headers || {}) };
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
  const response = await fetch(`${BASE}${path}`, { ...options, headers });
  if (response.status === 204) return null;
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = typeof data === "object" ? (data.detail || JSON.stringify(data)) : data;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return data;
}
export const get = (path) => api(path);
export const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
export const patch = (path, body) => api(path, { method: "PATCH", body: JSON.stringify(body) });
export const del = (path) => api(path, { method: "DELETE" });