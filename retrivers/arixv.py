
import arxiv
from langchain_core.documents import Document

client = arxiv.Client()

search = arxiv.Search(
    query="large language models",
    max_results=2
)

docs = [
    Document(
        page_content=paper.summary,
        metadata={"title": paper.title}
    )
    for paper in client.results(search)
]

for doc in docs:
    print(doc.metadata["title"])
    print(doc.page_content)
