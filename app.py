import os
import io
import json
import re
import traceback
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# LangChain - modern imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ----------------------------------
# Environment & Token Setup
load_dotenv() # This reads HF_TOKEN from your .env file
# ----------------------------------

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

VECTOR_DB = None
RETRIEVER = None

# ----------------------------------
# File Extraction
def extract_text_from_pdf(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text



# ----------------------------------
# AI Setup (Using local model via Ollama)
llm_model = os.getenv("LLM_MODEL", "llama3.2")
print(f"[setup] Using Local Model: {llm_model}")

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[setup] Using Device for Embeddings: {device}")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': device}
)

llm = OllamaLLM(model=llm_model)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# ----------------------------------
# API Routes
@app.route("/upload", methods=["POST"])
def upload():
    global VECTOR_DB, RETRIEVER
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        filename = file.filename.lower()
        file_bytes = file.read()

        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(file_bytes)
        else:
            return jsonify({"error": "Unsupported file type. Only PDF is allowed."}), 400

        if not text or not text.strip():
            return jsonify({"error": "No text found in file"}), 400

        print(f"[upload] Extracted {len(text)} characters")
        docs = text_splitter.create_documents([text])
        print(f"[upload] Created {len(docs)} chunks")
        
        # Initialize Vector Store
        VECTOR_DB = Chroma.from_documents(docs, embedding=embedding)
        RETRIEVER = VECTOR_DB.as_retriever()
        print("[upload] Vector DB ready")

        return jsonify({"status": "success", "chunks": len(docs)})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    if not RETRIEVER:
        return jsonify({"answer": "Upload a document first"}), 400

    try:
        question = request.json.get("question")
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="Answer strictly based on the context. Be concise.\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": RETRIEVER | format_docs, "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )

        def generate():
            for chunk in rag_chain.stream(question):
                yield chunk

        return app.response_class(generate(), mimetype='text/plain')

    except Exception as e:
        return jsonify({"answer": f"Ollama Error: {str(e)}"}), 500
@app.route("/summary", methods=["GET"])
def summary():
    if not RETRIEVER:
        return "Upload a document first", 400
    
    try:
        # 1. Broad Retrieval: Search for the core theme rather than just 'main points'
        # We increase 'k' to get more context for a better summary
        print("[summary] Invoking retriever for overview...")
        docs = RETRIEVER.vectorstore.similarity_search("General overview and key conclusions", k=8)
        
        if not docs:
            return "No content found to summarize.", 404

        # 2. Context Aggregation
        context = "\n".join([doc.page_content for doc in docs])
        
        # 3. Targeted Prompting for Bullet Points
        prompt = (
            "Generate a structured summary in Markdown format.\n"
            "- Use # for the main title.\n"
            "- Use ## for key sections.\n"
            "- Use bullet points for lists.\n"
            "- Highlight key terms in **bold**.\n"
            "- Focus on the most impactful information.\n\n"
            f"TEXT CONTEXT:\n{context}"
        )

        print("[summary] Generating bulleted synthesis...")
        
        def generate():
            for chunk in llm.stream(prompt):
                yield chunk
        
        return app.response_class(generate(), mimetype='text/plain')
        
    except Exception as e:
        print(f"SUMMARY ERROR: {e}")
        return f"Error: {str(e)}", 500


@app.route("/", methods=["GET"])
def home():
    return "✅ Backend Running"

if __name__ == "__main__":
    app.run(debug=True, port=5000)