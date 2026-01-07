import httpx

# Backend URLs
OLLAMA_URL = "http://localhost:11434"
VLLM_URL = "http://localhost:8080"  

def _detect_backend() -> str:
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


def chat(messages: list[dict], model: str = "qwen2.5:7b", max_tokens: int = 512) -> str:
    """Chat with the model. Works with both Ollama (local) and vLLM (prod)."""
    backend = _detect_backend()

    if backend == "ollama":
        response = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    elif backend == "vllm":
        # vLLM uses OpenAI-compatible API
        response = httpx.post(
            f"{VLLM_URL}/v1/chat/completions",
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.7,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    else:
        raise RuntimeError("No backend running. Start with: docker-compose up -d")


def health_check() -> dict:
    """Check backend status."""
    backend = _detect_backend()
    return {"backend": backend, "healthy": backend != "none"}


def main():
    status = health_check()
    if not status["healthy"]:
        print("No backend running!")
        print("  Local dev:  docker-compose up -d && docker exec ollama ollama pull qwen2.5:7b")
        print("  Production: docker-compose -f docker-compose.prod.yml up -d")
        return

    print(f"Backend: {status['backend']}")

    # Test chat
    response = chat([
        {"role": "user", "content": "Hello! Say hi in one sentence."}
    ])
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
