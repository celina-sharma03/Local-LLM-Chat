# Local LLM Chat

A complete local LLM pipeline built end-to-end: dataset prep → LoRA fine-tuning → quantization → benchmarking → served through a chat API and UI.

## Pipeline

### 1. Dataset Preparation
- Cleaned and split the CodeAlpaca dataset into train/val sets
- Analyzed token distribution and data quality before training

### 2. LoRA Fine-tuning
- Loaded TinyLlama 1.1B in 4-bit (BitsAndBytes)
- Fine-tuned with LoRA adapters via PEFT
- Adapters saved at **4.5 MB** vs. the full 2.2 GB base model

### 3. Quantization
- Merged base model + LoRA adapters → FP16
- Converted to INT8 (44% smaller than FP16)
- Converted to **INT4 (63% smaller than FP16)**
- Converted to GGUF via llama.cpp (47% smaller than FP16, CPU-runnable)

### 4. Benchmarking
Compared base, fine-tuned, and GGUF models on tokens/sec, VRAM, latency, and accuracy:

| Model | Tokens/sec | VRAM | Latency |
|-------|-----------|------|---------|
| Base | 10.51 | 4.0 GB | 3.71s |
| Fine-tuned | **20.31** | 4.0 GB | **1.92s** |
| GGUF | 7.33 | N/A (CPU) | 12.55s |

The fine-tuned model was ~2x faster than the base model at inference.

### 5. Serving
- FastAPI server with `/generate` and `/chat` endpoints
- Streamlit UI (chat + generate modes)
- Configurable temperature, top-k, top-p, and system prompt
- Dockerized for deployment

## Tech Stack
PyTorch · Hugging Face Transformers · PEFT (LoRA) · BitsAndBytes · llama.cpp (GGUF) · FastAPI · Streamlit · Docker

## Key takeaway
Fine-tuning a small model on a focused dataset can beat the base model on both speed and task accuracy — you don't need a giant model if the task is narrow enough.
