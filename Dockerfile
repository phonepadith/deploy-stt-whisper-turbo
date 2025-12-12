# Use a base image with PyTorch and CUDA support
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies (ffmpeg is required for audio processing)
RUN apt-get update && apt-get install -y ffmpeg git && apt-get clean

# Install Python dependencies
# We specify transformers>=4.45.0 because "turbo" models are recent
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    python-multipart \
    transformers>=4.45.0 \
    accelerate \
    datasets \
    scipy

# Copy the application code
COPY main.py .

# Expose the port
EXPOSE 8000

# Start the application
CMD ["python", "main.py"]