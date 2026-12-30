# Universal Multilingual PDF Chat AI
### Flask + Ollama (Qwen 2.5 7B) + BGE-M3 + Automatic Language & Gen-Z Slang Understanding

A complete, production-grade local AI application that enables users to upload PDF documents and ask questions naturally in **Gujarati**, **Gujlish** (Romanized Gujarati like `"aa pdf ma su 6"`), **Hindi**, **Hinglish**, **English**, **Sanskrit**, **Marathi**, and other Indian languages—including informal WhatsApp messaging, Gen-Z slang, abbreviations, phonetic spellings, and voice-typing errors.

---

## 🌟 Key Features

1. **Automatic Language & Script Detection**
   - Automatically detects writing scripts (Gujarati, Devanagari, Bengali, Gurmukhi, Tamil, Telugu, Kannada, Malayalam, Odia, Latin).
   - Distinguishes **Gujlish** vs **Hinglish** vs **English** without any manual dropdown.
   - Context-aware token disambiguation (e.g., `'6'` represents Gujarati `'છે'` in `"aa pdf ma su 6"`, but the number six in mathematical expressions).

2. **Gen-Z & WhatsApp Slang Comprehension**
   - Seamlessly resolves chat expressions like `gm`, `gn`, `brb`, `btw`, `idk`, `ikr`, `lol`, `fr`, `ngl`, `rn`, `asap`, `plz`, `pls`, `thx`, `ty`, `u`, `ur`, `wht`, `bc`.
   - Gujarati informal terms: `6`, `6e`, `6a`, `chhe`, `che`, `su`, `shu`, `kem`, `km`, `nathi`, `mare`, `mre`, `thay`, `thse`, `smjav`, `apo`, `joiye`, `ketla`.
   - Hindi informal terms: `h`, `hai`, `kya`, `kyu`, `q`, `bta`, `btao`, `smjhao`, `krdo`, `mein`, `nhi`, `mtlb`, `kaise`.

3. **Verbatim Original Text Preservation (Zero Hallucination)**
   - When users ask for original document text (e.g., `"guj ma smjav pn original english ma aap"` or `"original letter j aap plz"`):
     - The backend directly fetches and formats the **exact extracted text** from the PDF without asking the LLM to rewrite or invent names, dates, or emails.
     - Dual output: Natural explanation in Gujarati/Hindi/English + Verbatim original letter block.

4. **Precise Entity Counting**
   - For count questions like `"ketla all-rounder ch?"`, the pipeline analyzes structured tables/rosters and provides verified counts to avoid LLM miscounting.

5. **Grounded Source Citations**
   - Every factual answer includes verified document citations generated in Python:
     `Source: SmitPatelOfferLetter.pdf · p. 1`

6. **ChatGPT-Style Premium UI**
   - Sleek dark theme (deep charcoal/navy with restrained violet accents) + clean light theme toggle.
   - Drag-and-drop PDF upload zone, real-time indexing progress bar.
   - Interactive prompt chips, multiline auto-resizing composer, copy-answer button, conversation history persistence.
   - Fully responsive for desktop, tablet, and mobile (collapsible drawer).

---

## 🛠️ Technology Stack

- **Backend**: Python 3.10+, Flask 3.1+
- **Chat inference**: [Ollama](https://ollama.com/) locally or [Groq](https://console.groq.com/keys) online
- **Embeddings**: Ollama `bge-m3` (used for document indexing and retrieval)
- **Chat Model**: `qwen2.5:7b` (Configurable via `CHAT_MODEL`)
- **Embedding Model**: `bge-m3` (1024-dim multilingual embeddings via `EMBEDDING_MODEL`)
- **PDF Extraction**: PyMuPDF (`fitz` / `pymupdf`)
- **OCR Engine**: RapidOCR with ONNX Runtime; optional `pytesseract` + `Pillow` fallback when Tesseract is installed
- **Database & Vectors**: SQLite (WAL mode) + Persistent NumPy vector index
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (no external CDN dependencies required)

---

## 🚀 Quick Start on Windows

### 1. Prerequisites
- **Python 3.10+** (Tested on Python 3.11)
- **Ollama** installed and running on Windows. Download from [ollama.com](https://ollama.com/).

### 2. Pull Required Models
Open PowerShell or Command Prompt:
```powershell
ollama pull qwen2.5:7b
ollama pull bge-m3
```

Ensure Ollama is running:
```powershell
ollama serve
```

### 3. Install Python Dependencies
In the project directory:
```powershell
pip install -r requirements.txt
```

*(Optional OCR for scanned PDFs)*:
Install [Tesseract-OCR for Windows](https://github.com/UB-Mannheim/tesseract/wiki). If installed in a non-standard path, add to `.env`:
```text
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 4. Run the Application
```powershell
python app.py
```
This will automatically launch `http://127.0.0.1:5000/` in your default browser!

### Production Server (Linux)
Gunicorn is installed on non-Windows platforms with `requirements.txt`. Run one worker because the PDF indexer and chat cancellation state are process-local:
```sh
gunicorn --bind "0.0.0.0:${PORT:-5000}" --workers 1 --threads 4 --timeout 120 app:app
```
Set `PORT` in the hosting environment as needed. Keep the `.env` file and API keys out of source control.

---

## 🧪 Acceptance Test Verification

You can run the end-to-end automated test suite:
```powershell
python tests/smoke_test.py
```

### Test Scenarios Covered:
| # | User Input | Expected Behavior |
|---|---|---|
| 1 | `aa pdf ma su 6` | Understands Gujlish request for summary and answers in natural Gujlish/Gujarati. |
| 2 | `guj ma smjav pn original english ma aap` | Provides Gujarati explanation and displays the verbatim English letter. |
| 3 | `original letter j aap plz` | Returns extracted original text verbatim without hallucinating or rewriting. |
| 4 | `isko short m btao` | Understands Hinglish and provides a concise summary (1-3 sentences). |
| 5 | `gm, aa pdf ma internship ketla time ni 6?` | Identifies greeting `gm` + question, retrieves internship duration (6 months). |
| 6 | `ketla all-rounder ch?` | Accurately counts 3 All-rounders from `Naghoi_Black_XI_Squad_Report.pdf`. |
| 7 | `aa answer kya thi avyo?` | Returns the source document and page number where the fact was found. |
| 8 | Multilingual questions | Asks in Gujarati, Hindi, English, Sanskrit, etc., and responds in kind. |
| 9 | Unanswered queries | Truthfully states that the information is not present in the uploaded document. |
| 10 | App restart | Persists documents, vectors, and chat history across server restarts. |

---

## 📁 Project Structure

```text
pdf_chat_rag/
├── app.py                # Flask application, RAG pipeline, language engine
├── index.html            # Premium responsive UI (Dark & Light themes)
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables template
├── README.md             # Project documentation & guide
├── uploads/              # Uploaded PDF storage
├── sample_docs/          # Pre-configured test PDFs (Offer Letter & Squad Report)
├── data/
│   ├── database/         # SQLite database (app.db)
│   ├── extracted_text/   # Extracted text per document (.txt and .json)
│   └── vector_store/     # Persistent embeddings (.npy)
├── logs/                 # Application log files
└── tests/
    └── smoke_test.py     # Automated test suite
```

---

## ⚙️ Configuration (`.env`)

You can create a `.env` file to customize parameters:

```ini
# Models
CHAT_MODEL=qwen2.5:7b
EMBEDDING_MODEL=bge-m3
OLLAMA_BASE_URL=http://127.0.0.1:11434
CHAT_PROVIDER=ollama
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b

# Server
HOST=127.0.0.1
PORT=5000
NO_BROWSER=0

# RAG Tuning
TOP_K=6
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
OLLAMA_NUM_CTX=8192
TEMPERATURE=0.2
```

To use Groq for online chat, set `CHAT_PROVIDER=groq` and put your Groq API key in `GROQ_API_KEY` in `.env`. The key stays on the Flask server and is never sent to the browser. Keep Ollama running with `bge-m3`; it is still required for PDF embeddings and retrieval. The model selector includes Groq alongside available Ollama models.

---

## 📄 License
MIT License. Built for universal accessibility and grounded multilingual AI research.
