# DeepEncoder + ColPali Hybrid RAG Demo

A demonstration of hybrid Retrieval-Augmented Generation (RAG) architecture combining:
- **DeepSeek-OCR's compression capabilities** for efficient document processing
- **ColPali's visual retrieval system** for enhanced multimodal understanding

## Features

- **Pure DeepEncoder RAG**: Document compression and text-based retrieval
- **Hybrid Architecture**: Combines DeepEncoder compression with ColPali visual retrieval
- **Performance Comparison**: Side-by-side evaluation of both approaches
- **Mock Implementation**: Ready-to-run demo with simulated DeepSeek-OCR

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -e .
   ```

2. **Prepare Data**
   ```bash
   mkdir -p examples/data
   # Add your PDF documents to examples/data/
   ```

3. **Run Demo**
   ```bash
   python demo.py
   ```

## Architecture

### DeepEncoderRAG
- Compresses documents using DeepSeek-OCR technology
- Efficient storage and retrieval
- Text-focused approach

### HybridDeepEncoderColpaliRAG
- Combines DeepEncoder compression with ColPali visual understanding
- Enhanced multimodal retrieval capabilities
- Best of both worlds approach

## Current Status

- ✅ Complete architecture implementation
- ✅ Mock DeepSeek-OCR for demonstration
- ⏳ Real DeepSeek-OCR API integration (coming soon)
- ⏳ Production optimizations

## Requirements

- Python 3.10+
- PyTorch
- Transformers
- ColPali Engine
- LanceDB

## License

MIT License