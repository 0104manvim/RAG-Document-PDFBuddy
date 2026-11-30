
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

print("Step 1: Loading PDF...", flush=True)

data = PyPDFLoader("document loaders/deep_learning.pdf")
docs = data.load()

print("PDF loaded successfully!", len(docs), flush=True)

print("Step 2: Splitting documents...", flush=True)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks), flush=True)

print("Step 3: Loading FastEmbed model...", flush=True)

embeddings = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Step 4: Testing embedding model...", flush=True)

test = embeddings.embed_query("What is GRU?")
print("Embedding generated! Dimension:", len(test), flush=True)

print("Step 5: Creating ChromaDB...", flush=True)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("Step 6: Database created successfully!", flush=True)
