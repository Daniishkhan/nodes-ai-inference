# Nodes AI

LLM inference API with dual backend support - Ollama for local development, vLLM for production.

## Features

- **Dual Backend Support** - Ollama (dev/Mac) and vLLM (prod/GPU)
- **Auto-Detection** - Automatically detects which backend is running
- **Qwen2.5-7B** - Default model for both backends
- **OpenAI-Compatible API** - Drop-in replacement for OpenAI endpoints
- **Docker Compose** - Simple deployment for both environments

## Prerequisites

- Python 3.13+
- Docker & Docker Compose
- **Production only:** NVIDIA GPU with CUDA support + HuggingFace token

## Quick Start (Local Development)

```bash
# Start Ollama
docker-compose up -d

# Pull the model
docker exec ollama ollama pull qwen2.5:7b

# Start the API server
uv run uvicorn api:app --reload
```

The API will be available at `http://localhost:8000`

## Production Setup

1. Copy the environment file and add your HuggingFace token:
   ```bash
   cp .env.example .env
   # Edit .env and add your HF_TOKEN
   ```

2. Start vLLM with GPU support:
   ```bash
   docker-compose -f docker-compose.prod.yml up -d
   ```

3. Start the API server:
   ```bash
   uv run uvicorn api:app --host 0.0.0.0 --port 8000
   ```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check backend status |
| `/chat` | POST | Chat with the LLM |
| `/models` | GET | List available models |
| `/v1/chat/completions` | POST | OpenAI-compatible endpoint |

## Usage Examples

### Health Check

```bash
curl http://localhost:8000/health
```

### Chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 512
  }'
```

### Python

```python
import httpx

response = httpx.post(
    "http://localhost:8000/chat",
    json={
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 512
    }
)
print(response.json()["response"])
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | HuggingFace token (required for production vLLM) |
