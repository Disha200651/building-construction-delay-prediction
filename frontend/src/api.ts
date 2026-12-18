const API_BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? "").replace(/\/$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export interface ApiFieldError {
  field?: string;
  message: string;
}

export class ApiError extends Error {
  status: number;
  errors: ApiFieldError[];

  constructor(message: string, status: number, errors: ApiFieldError[] = []) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errors = errors;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let payload: any = null;
  try {
    payload = await res.json();
  } catch {
    // non-JSON error body
  }
  let message = `Request failed (${res.status})`;
  let errors: ApiFieldError[] = [];
  const detail = payload?.detail;
  if (typeof detail === "string") {
    message = detail;
  } else if (Array.isArray(detail)) {
    errors = detail.map((d: any) => ({
      field: Array.isArray(d?.loc) ? d.loc.filter((x: any) => x !== "body").join(".") : undefined,
      message: String(d?.msg ?? d),
    }));
    message = errors.map((e) => (e.field ? `${e.field}: ${e.message}` : e.message)).join("; ") || message;
  } else if (detail && typeof detail === "object") {
    message = detail.message ?? message;
  }
  if (Array.isArray(payload?.errors) && payload.errors.length) {
    errors = payload.errors.map((e: any) => ({ field: e.field, message: String(e.message ?? "") }));
  }
  return new ApiError(message, res.status, errors);
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(apiUrl(path), { headers: { Accept: "application/json" } });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiPost<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(apiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiUpload<T>(path: string, file: File): Promise<T> {
  const form = new FormData();
  form.append("file", file, file.name);
  const res = await fetch(apiUrl(path), { method: "POST", body: form, headers: { Accept: "application/json" } });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiDownload(path: string, filename: string): Promise<void> {
  const res = await fetch(apiUrl(path));
  if (!res.ok) throw await parseError(res);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}
