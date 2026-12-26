# 📄 Assistant IA – Chatbot PDF (RAG)

Application web permettant d'importer un document PDF et de poser des questions en langage naturel. L'assistant s'appuie sur une architecture **RAG (Retrieval-Augmented Generation)** pour générer des réponses strictement basées sur le contenu du document, tout en citant les pages sources.

## 🛠️ Stack technique
- **Langage :** Python 3.13
- **Orchestration IA :** LangChain
- **Base vectorielle :** FAISS (`faiss-cpu`)
- **Modèles (Google Gemini API) :** `gemini-embedding-001` (embeddings) & `gemini-3.5-flash-lite` (LLM)
- **Extraction PDF :** PyPDF
- **Interface web :** Streamlit

## ⚙️ Installation et lancement

1. Cloner le dépôt :
   ```bash
   git clone [https://github.com/TON-PSEUDO/rag-assistant-pdf.git](https://github.com/martindtakeu/rag-assistant-pdf.git)
   cd rag-assistant-pdf