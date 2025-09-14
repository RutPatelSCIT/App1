import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx
import json

# Initialize the FastAPI app
app = FastAPI()

# Configure CORS (Cross-Origin Resource Sharing) to allow the frontend to communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for simplicity, restrict in production
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"],  # Allow all headers
)

# Define the Ollama API endpoint
OLLAMA_API_URL = "http://localhost:11434/api/generate"

# Create a reusable HTTP client
async def get_http_client():
    async with httpx.AsyncClient(timeout=None) as client:
        yield client

# Define the main chat endpoint
@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """
    This endpoint receives a user's message, sends it to the Ollama API,
    and streams the response back to the frontend.
    """
    try:
        # Get the user's message from the request body
        body = await request.json()
        user_message = body.get("message")
        if not user_message:
            return {"error": "Message is required"}, 400

        # Prepare the data to be sent to the Ollama API
        data = {
            "model": "tinyllama",
            "prompt": user_message,
            "stream": True  # Enable streaming responses
        }

        # Define an async generator to stream the response from Ollama
        async def stream_generator():
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", OLLAMA_API_URL, json=data) as response:
                        # Raise an exception for bad status codes
                        response.raise_for_status()
                        # Stream the response content line by line
                        async for chunk in response.aiter_bytes():
                            # Ollama streams JSON objects separated by newlines
                            # We decode and send them as they arrive.
                            yield chunk
            except httpx.RequestError as e:
                error_message = f"Error connecting to Ollama: {e}"
                print(error_message)
                yield json.dumps({"error": error_message, "done": True}).encode("utf-8") + b"\n"
            except Exception as e:
                error_message = f"An unexpected error occurred: {e}"
                print(error_message)
                yield json.dumps({"error": error_message, "done": True}).encode("utf-8") + b"\n"


        # Return a streaming response that uses the generator
        return StreamingResponse(stream_generator(), media_type="application/x-ndjson")

    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return {"error": "An internal server error occurred"}, 500

# To run this backend:
# 1. Make sure you have FastAPI and uvicorn installed: pip install fastapi uvicorn httpx
# 2. Make sure Ollama is running and you have pulled the tinyllama model: ollama pull tinyllama
# 3. Run the server: uvicorn main:app --reload

