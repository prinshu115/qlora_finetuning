
# qLoRA Fine-Tuning LLM (Production-Ready)

This repository provides an end-to-end **qLoRA fine-tuning pipeline** using:
- Hugging Face Transformers
- PEFT (qLoRA)
- BitsAndBytes (4-bit quantization)
- PyTorch

## Features
- Memory-efficient qLoRA fine-tuning
- Supports instruction datasets
- Ready for GitHub portfolio
- Clean modular structure

## Setup
```bash
pip install -r requirements.txt
```

## Train
```bash
python train.py
```

## Inference
```bash
python inference.py
```
