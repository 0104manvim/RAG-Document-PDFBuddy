from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
from langchain_core.documents import Document

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "doc1"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "doc2"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "doc3"})
]


embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore=Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="chroma-db"
)
result=vectorstore.similarity_search("what is used for data analysis ?",k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)

retriver=vectorstore.as_retriever()

docs=retriver.invoke("explain deep learning")

for d in docs :
    print(d.page_content)