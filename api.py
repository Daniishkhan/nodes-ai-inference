from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx

app = FastAPI(
    title="Nodes AI API",
    description="API for interacting with LLM models (Ollama for dev, vLLM for prod)",
    version="0.1.0",
)

# Backend URLs
OLLAMA_URL = "http://localhost:11434"
VLLM_URL = "http://localhost:8080"

# Default model
DEFAULT_MODEL_OLLAMA = "qwen2.5:7b"
DEFAULT_MODEL_VLLM = "Qwen/Qwen2.5-7B-Instruct"


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str | None = None  # Auto-detected based on backend
    max_tokens: int = 512
    temperature: float = 0.7

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "messages": [{"role": "user", "content": "Hello, how are you?"}],
                    "max_tokens": 512,
                    "temperature": 0.7,
                }
            ]
        }
    }


class ChatResponse(BaseModel):
    response: str
    backend: str
    model: str


class HealthResponse(BaseModel):
    status: str
    backend: str
    healthy: bool
    model: str


def _detect_backend() -> str:
    """Detect which backend is running."""
    try:
        httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2.0)
        return "ollama"
    except httpx.RequestError:
        pass
    try:
        httpx.get(f"{VLLM_URL}/health", timeout=2.0)
        return "vllm"
    except httpx.RequestError:
        pass
    return "none"


def _get_default_model(backend: str) -> str:
    """Get default model for the backend."""
    if backend == "ollama":
        return DEFAULT_MODEL_OLLAMA
    elif backend == "vllm":
        return DEFAULT_MODEL_VLLM
    return "unknown"


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Check if the LLM backend is running."""
    backend = _detect_backend()
    return HealthResponse(
        status="ok" if backend != "none" else "no backend",
        backend=backend,
        healthy=backend != "none",
        model=_get_default_model(backend),
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    """Send a chat message to the LLM and get a response."""
    backend = _detect_backend()

    if backend == "none":
        raise HTTPException(
            status_code=503,
            detail="No LLM backend running. Start with: docker-compose up -d",
        )

    # Use provided model or default for backend
    model = request.model or _get_default_model(backend)
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    try:
        if backend == "ollama":
            response = httpx.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "num_predict": request.max_tokens,
                        "temperature": request.temperature,
                    },
                },
                timeout=120.0,
            )
            response.raise_for_status()
            content = response.json()["message"]["content"]

        elif backend == "vllm":
            response = httpx.post(
                f"{VLLM_URL}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": request.max_tokens,
                    "temperature": request.temperature,
                },
                timeout=120.0,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]

        return ChatResponse(response=content, backend=backend, model=model)

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Backend error: {str(e)}")


@app.get("/models", tags=["Models"])
def list_models():
    """List available models."""
    backend = _detect_backend()

    if backend == "ollama":
        try:
            response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10.0)
            response.raise_for_status()
            models = response.json().get("models", [])
            return {"backend": backend, "models": [m["name"] for m in models]}
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=str(e))

    elif backend == "vllm":
        try:
            response = httpx.get(f"{VLLM_URL}/v1/models", timeout=10.0)
            response.raise_for_status()
            models = response.json().get("data", [])
            return {"backend": backend, "models": [m["id"] for m in models]}
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=str(e))

    raise HTTPException(status_code=503, detail="No backend running")


# OpenAI-compatible endpoint for easier integration
@app.post("/v1/chat/completions", tags=["OpenAI Compatible"])
def chat_completions(request: ChatRequest):
    """OpenAI-compatible chat completions endpoint."""
    result = chat(request)
    return {
        "id": "chatcmpl-nodes",
        "object": "chat.completion",
        "model": result.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.response},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
