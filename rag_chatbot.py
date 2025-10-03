# rag_multi_chatbot_free.py

import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from PyPDF2 import PdfReader
from docx import Document
from langchain_ollama import OllamaLLM

# ----------------- 1. Load documents -----------------
def load_text_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def load_pdf(file_path):
    pdf = PdfReader(file_path)
    text = ""
    for page in pdf.pages:
        text += page.extract_text() + "\n"
    return text

def load_docx(file_path):
    doc = Document(file_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

def load_document(file_path):
    if file_path.endswith(".txt"):
        return load_text_file(file_path)
    elif file_path.endswith(".pdf"):
        return load_pdf(file_path)
    elif file_path.endswith(".docx"):
        return load_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

# ----------------- 2. Split documents into chunks -----------------
def split_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

# ----------------- 3. Load all files from folder -----------------
def load_documents_from_folder(folder_path):
    all_chunks = []
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if file_name.endswith((".txt", ".pdf", ".docx")):
            text = load_document(file_path)
            chunks = split_text(text)
            all_chunks.extend(chunks)
            print(f"Loaded {file_name}, {len(chunks)} chunks")
    return all_chunks

# ----------------- 4. Create embeddings and FAISS index -----------------
def create_faiss_index(chunks):
    # Using HuggingFace embeddings (free)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

# ----------------- 5. Build RAG chatbot -----------------
def build_rag_chatbot(vector_store):
    # Using Ollama local LLM (free, offline)
    llm = OllamaLLM(
    model="llama2",
    cli_path=r"C:\Users\SUHANI\AppData\Local\Programs\Ollama\ollama.exe")
    # llm = Ollama(model="llama2")  # replace with your Ollama model
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=False  # True if you want to see sources
    )
    return qa

# ----------------- Main -----------------
if __name__ == "__main__":
    folder_path = input("Enter path to your folder containing documents: ")
    chunks = load_documents_from_folder(folder_path)
    
    vector_store = create_faiss_index(chunks)
    chatbot = build_rag_chatbot(vector_store)

    print("\nChatbot is ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() in ["exit", "quit"]:
            break
        answer = chatbot.invoke({"query": query})["result"]
        # answer = chatbot.run(query)
        print("Bot:", answer)
