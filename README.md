# RAG_PDF-Chatbot

A web app that lets you upload any PDF and ask questions about it using RAG (Retrieval Augmented Generation) with LangChain and Google Gemini.

# What is RAG?

RAG stands for Retrieval Augmented Generation.

Normal LLMs like ChatGPT only know what they were trained on. If you ask about your personal documents, company policies, or any custom data — they don't know.

RAG solves this by giving the LLM access to your own documents at query time.

### How it works

1. Your PDF is loaded and split into small chunks
2. Each chunk is converted into numbers (embeddings) that capture its meaning
3. These embeddings are stored in a vector database (FAISS)
4. When you ask a question, it is also converted into embeddings
5. The most similar chunks are retrieved from the database
6. Those chunks + your question are sent to Gemini
7. Gemini answers based only on your document

## How It Works

1. Upload a PDF
2. PDF is split into chunks and stored in a FAISS vector database
3. Ask a question
4. Relevant chunks are retrieved and sent to Gemini
5. Gemini answers based only on your PDF content

## Features

- Upload any PDF file
- Ask unlimited questions about your PDF
- Answers are based only on PDF content — no hallucination
- See relevant chunks used to generate the answer

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- FAISS Vector Database
