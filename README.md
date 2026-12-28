
# AI & ML Document Assistant

## Project Overview
AI & ML Document Assistant is a PDF-based Question Answering application developed using Python, Streamlit, FAISS, Sentence Transformers, and Ollama.

It allows users to upload questions about an AI & ML PDF document and receive relevant answers using a locally running Large Language Model (LLM).

## Features
- Extracts text from PDF documents.
- Splits document text into smaller chunks.
- Generates text embeddings using Sentence Transformers.
- Uses FAISS for semantic similarity search.
- Uses Ollama and Llama 3.2 (3B) for answer generation.
- Displays answers with source page numbers.
- Runs locally without requiring a paid AI API.

## Technologies Used
- Python
- Streamlit
- FAISS
- Sentence Transformers
- NumPy
- PyPDF
- Ollama
- Llama 3.2 (3B)

## Project Structure

Reducate_AI_Internship/
|
|-- app.py
|-- requirements.txt
|-- README.md
|
|-- data/
|   |-- AI & ML DIGITAL NOTES.pdf
|
|-- venv/

## Installation

### Step 1: Clone or open the project

Open the project folder in VS Code.

### Step 2: Create virtual environment

python -m venv venv

### Step 3: Activate virtual environment

Windows PowerShell:

venv\Scripts\Activate.ps1

### Step 4: Install dependencies

pip install -r requirements.txt

### Step 5: Install Ollama

Download Ollama from:

https://ollama.com/download

### Step 6: Download the AI model

ollama pull llama3.2:3b

### Step 7: Run Ollama

Ollama must be running in the background.

### Step 8: Start the application

streamlit run app.py

### Step 9: Open in browser

http://localhost:8501

## How It Works

1. The application reads the AI & ML PDF document.
2. PDF content is divided into smaller text chunks.
3. Sentence Transformers converts chunks into embeddings.
4. FAISS stores and searches the embeddings.
5. The user's question is converted into an embedding.
6. Relevant document chunks are retrieved.
7. Ollama Llama 3.2 generates an answer using the retrieved context.
8. The answer and source pages are displayed in Streamlit.

## Model Information

Embedding Model: all-MiniLM-L6-v2

Language Model: Llama 3.2 (3B)

Vector Database: FAISS

## Author

Developed as part of the AI & ML Internship.
