# 🤖 RAG Document Chatbot

### Chat with your documents. Get answers backed by your content.

A Retrieval-Augmented Generation (RAG) application that lets you upload PDF and TXT documents, ask questions, and receive AI-generated answers based on the information in your files.

Powered by **NVIDIA Nemotron**, **LangChain**, **FastEmbed**, and **ChromaDB**.

---

## ✨ Features

- 📄 **Document Upload** — Upload your own PDF and TXT files.
- ✂️ **Text Chunking** — Split documents into smaller, meaningful chunks for efficient retrieval.
- 🔍 **Semantic Search** — Retrieve relevant information using FastEmbed embeddings.
- 🧠 **RAG Pipeline** — Generate context-aware answers using retrieved document content.
- ⚡ **MMR Retrieval** — Improve retrieval diversity and relevance.
- 💬 **Interactive Chat** — Ask questions and get responses through a Streamlit interface.
- 📚 **Source References** — View the document sources used to generate answers.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| LangChain | RAG pipeline and orchestration |
| NVIDIA Nemotron | LLM for answer generation |
| FastEmbed | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF document loading |

---

## 🔄 How It Works

1. **Upload** — Select a PDF or TXT document.
2. **Process** — Extract text and split it into chunks.
3. **Embed** — Convert text chunks into vector embeddings.
4. **Retrieve** — Find relevant chunks using semantic search and MMR.
5. **Generate** — Pass retrieved context to NVIDIA Nemotron.
6. **Answer** — Receive a response with supporting source references.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd RAG-Document-Chatbot
```

### 2. Create a Virtual Environment

```bash
uv venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
NVIDIA_API_KEY=your_nvidia_api_key
```

Get your API key from [NVIDIA API Catalog](https://build.nvidia.com/).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
uv run python -m streamlit run app.py
```

Open the local URL displayed in your terminal to use the chatbot.

---

## 📁 Project Structure

```text
RAG-Document-Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env                 # Not committed to GitHub
```

---

## 🔐 Security

- API credentials are stored in environment variables.
- Sensitive configuration files are excluded using `.gitignore`.
- Users upload their own documents for processing.

---

## 💡 Future Enhancements

- Support for additional document formats.
- Multi-document conversations.
- Improved retrieval and ranking strategies.
- Conversation memory and chat history.

---

<p align="center">
  <b>Built with Python, LangChain & NVIDIA AI ⚡</b>
</p>