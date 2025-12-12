import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.responses import RedirectResponse
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import uvicorn
import os
import shutil
import logging

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_ID = "Phonepadith/whisper-3-large-turbo-lao-finetuned-v1"
PORT = 8000

# --- App Definition with Swagger Metadata ---
description = """
Lao STT API using fine-tuned Whisper 3 Large Turbo.
This API mimics the OpenAI Audio API format for compatibility with Open WebUI.

## Features
* **Lao Language Optimized**: Uses `Phonepadith/whisper-3-large-turbo-lao-finetuned-v1`.
* **OpenAI Compatible**: Drop-in replacement for `/v1/audio/transcriptions`.
"""

app = FastAPI(
    title="Lao Whisper STT API",
    description=description,
    version="1.0.0",
    contact={
        "name": "API Maintainer",
        "url": "https://huggingface.co/Phonepadith/whisper-3-large-turbo-lao-finetuned-v1",
    },
    docs_url="/docs", # Swagger UI
    redoc_url="/redoc" # ReDoc UI
)

# --- Load Model (Global) ---
logger.info(f"Loading model: {MODEL_ID}...")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

try:
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch_dtype, 
        low_cpu_mem_usage=True, 
        use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=16,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=device,
    )
    logger.info(f"Model loaded successfully on {device}!")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise e

# --- Endpoints ---

@app.get("/", include_in_schema=False)
async def redirect_root_to_docs():
    """Redirects root to the Swagger UI."""
    return RedirectResponse(url="/docs")

@app.get(
    "/health",
    tags=["System"],
    summary="Health Check",
    description="Check if the model is loaded and the API is running."
)
def health_check():
    return {"status": "ok", "model": MODEL_ID, "device": device}

@app.post(
    "/v1/audio/transcriptions",
    tags=["OpenAI Compatible"],
    summary="Transcribe Audio",
    description="Transcribes audio into text. Compatible with OpenAI's `v1/audio/transcriptions` endpoint.",
    status_code=status.HTTP_200_OK
)
async def transcribe(
    file: UploadFile = File(..., description="The audio file to transcribe (wav, mp3, m4a, etc)."),
    model: str = Form("default", description="ID of the model to use. Ignored here as we use the pre-loaded Lao model."),
    language: str = Form("la", description="The language of the input audio. Defaults to 'la' (Lao)."),
    response_format: str = Form("json", description="The format of the transcript output (json, text).")
):
    temp_filename = f"temp_{file.filename}"
    
    try:
        # Save uploaded file temporarily
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Run Inference
        logger.info(f"Transcribing file: {file.filename}...")
        
        # We explicitly hint 'la' (Lao) to help the model context
        result = pipe(temp_filename, generate_kwargs={"language": language})
        text = result["text"]
        
        logger.info(f"Transcription complete: {text[:50]}...")

        # Handle response formats (basic support)
        if response_format == "text":
            return text
        
        return {"text": text}

    except Exception as e:
        logger.error(f"Error during transcription: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Cleanup
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)