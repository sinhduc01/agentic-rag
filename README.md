# Legal Research RAG System

**Agentic RAG system for legal research with hybrid search, knowledge graphs, and Vietnamese language support.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## ✨ Features

- 🔍 **Hybrid Search** - Dense embeddings + BM25 sparse retrieval
- 📊 **Knowledge Graph** - Entity relationships in FalkorDB (Redis-based)
- 🤖 **Agentic Workflow** - LangGraph orchestration with self-critique
- 📄 **Vietnamese OCR** - DeepSeek OCR for scanned PDFs
- ⚖️ **Legal Entities** - Extract statutes, case law, concepts, authorities
- 🎯 **Parent-Child Chunking** - Precise retrieval with rich context

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Google API key ([Get it here](https://makersuite.google.com/app/apikey))

### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd agentic-rag

# Create virtual environment (any method works)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
```

### 2. Configure

Edit `.env` and add your API key:
```bash
GOOGLE_API_KEY=your_key_here
```

**For remote servers**, update these (otherwise use defaults):
```bash
MILVUS_URI=http://your-server:19530
MILVUS_TOKEN=user:password
FALKORDB_HOST=your-server
FALKORDB_PORT=6379
```

### 3. Start Services

**Option A: Local Docker (default)**
```bash
docker compose up -d
```

**Option B: Using remote servers**
Skip this step if using remote Milvus/FalkorDB (configured in `.env`)

### 4. Initialize Database

```bash
python scripts/init_system.py
```

### 5. Run Application

**Terminal 1 - API Server:**
```bash
python src/api/main.py
```

**Terminal 2 - Web UI:**
```bash
streamlit run src/ui/app.py
```

**Access:** http://localhost:8501

## 📚 Usage

### Web Interface

1. **Upload PDF** - Drag & drop legal research papers
2. **Ask Questions** - Natural language queries
3. **View Sources** - See citations and entity relationships

### API

```bash
# Upload document
curl -X POST "http://localhost:8000/api/ingest/" \
  -F "file=@paper.pdf"

# Query
curl -X POST "http://localhost:8000/api/query/" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the tax regulations?"}'

# Get stats
curl "http://localhost:8000/api/query/stats"
```

## 🏗️ Architecture

```
┌─────────────┐
│   PDF Doc   │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────┐
│  PDF → Markdown Conversion  │
│  (Docling + DeepSeek OCR)   │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   Parent-Child Chunking     │
│   + Entity Extraction       │
└──────┬──────────────────────┘
       │
       ├──────────────┬─────────────┐
       ▼              ▼             ▼
  ┌─────────┐   ┌─────────┐  ┌──────────┐
  │ Milvus  │   │FalkorDB │  │  Gemini  │
  │ Vectors │   │  Graph  │  │   LLM    │
  └─────────┘   └─────────┘  └──────────┘
       │              │             │
       └──────────────┴─────────────┘
                      │
                      ▼
              ┌───────────────┐
              │  LangGraph    │
              │  Agent Flow   │
              └───────┬───────┘
                      │
                      ▼
              ┌───────────────┐
              │   Response    │
              └───────────────┘
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Google Gemini 2.5 Flash |
| **OCR** | DeepSeek OCR (vLLM) |
| **Vector DB** | Milvus |
| **Graph DB** | FalkorDB (Redis) |
| **Orchestration** | LangGraph |
| **Backend** | FastAPI |
| **Frontend** | Streamlit |
| **PDF Processing** | Docling + PyMuPDF |

## 📁 Project Structure

```
agentic-rag/
├── src/
│   ├── api/              # FastAPI routes
│   ├── agent/            # LangGraph workflow
│   ├── config/           # Settings & prompts
│   ├── ingestion/        # PDF processing
│   ├── retrieval/        # Hybrid search
│   ├── storage/          # Database clients
│   ├── ui/               # Streamlit interface
│   └── utils/            # Logging utilities
├── scripts/              # Setup & admin scripts
├── data/                 # Local data storage
├── docker-compose.yml    # Infrastructure setup
├── requirements.txt      # Python dependencies
└── .env                  # Configuration (create from .env.example)
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Gemini API key | **Required** |
| `MILVUS_URI` | Milvus connection URI | - |
| `MILVUS_HOST` | Milvus host | `localhost` |
| `MILVUS_PORT` | Milvus port | `19530` |
| `FALKORDB_HOST` | FalkorDB host | `localhost` |
| `FALKORDB_PORT` | FalkorDB port | `6379` |
| `VLLM_API_URL` | vLLM endpoint for OCR | - |

### For Vietnamese PDFs

Enable DeepSeek OCR for scanned PDFs:
```bash
USE_VLLM_FOR_SCANNED_PDFS=true
VLLM_API_URL=http://your-vllm-server:8000/v1/chat/completions
VLLM_MODEL=deepseek-ai/deepseek-vl2
```

## 🐳 Docker Services

**Local deployment** (docker-compose.yml):
- **FalkorDB**: Port 6379 (graph database + browser on 3000)

**Remote deployment**:
- Configure URIs in `.env` and skip `docker compose up`

## 🧪 Testing

```bash
# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## 🐛 Troubleshooting

### Connection Issues

**Milvus connection timeout:**
```bash
# Check connection
curl http://localhost:19530/healthz
```

**FalkorDB connection failed:**
```bash
# Test Redis connection
redis-cli -h localhost -p 6379 ping
```

### OCR Not Working

1. Ensure vLLM server is running
2. Check `VLLM_API_URL` in `.env`
3. Test endpoint: `curl http://your-vllm-server:8000/health`

### Import Errors

```bash
# Add to PYTHONPATH
export PYTHONPATH=$PWD:$PYTHONPATH  # Linux/Mac
set PYTHONPATH=%CD%;%PYTHONPATH%     # Windows CMD
$env:PYTHONPATH="$PWD;$env:PYTHONPATH"  # Windows PowerShell
```

## 📈 Performance Tips

1. **Chunk Sizes** - Adjust in `.env`:
   - `CHILD_CHUNK_SIZE=512` (precision)
   - `PARENT_CHUNK_SIZE=2048` (context)

2. **Search Parameters**:
   - `TOP_K_RESULTS=10` (retrieval count)
   - `HYBRID_SEARCH_RERANK_K=5` (final results)

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- [Milvus](https://milvus.io/) - Vector database
- [FalkorDB](https://www.falkordb.com/) - Graph database
- [LangChain](https://www.langchain.com/) - LLM framework
- [DeepSeek](https://www.deepseek.com/) - OCR model
- [Google Gemini](https://ai.google.dev/) - LLM API

---

**Built with ❤️ for legal research**
