from utils.loader import load_documents
from utils.retriever import build_vector_db
from utils.llm import load_llm
from utils.web_search import search_web
from utils.prompts import build_prompt

# new modules
from utils.query_rewriter import rewrite_query
from utils.multi_query import generate_queries
from utils.reranker import rerank

DATA_PATH = "data"

print("Loading documents...")
documents = load_documents(DATA_PATH)

print("Building vector database...")
vector_db, vector_retriever, bm25_retriever = build_vector_db(documents)

llm = load_llm()

print("\nSystem ready. Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    print("\nRewriting query...")
    rewritten_query = rewrite_query(llm, query)

    print("Generating multiple search queries...")
    search_queries = generate_queries(llm, rewritten_query)

    print("\nSearching documents...")

    retrieved_docs = []

    for q in search_queries:
        vector_docs = vector_retriever.invoke(query)
        bm25_docs = bm25_retriever.invoke(query)

        docs = vector_docs + bm25_docs
        retrieved_docs.extend(docs)

    if len(retrieved_docs) == 0:
        print("No relevant document content found. Searching internet...")
        web_data = search_web(query)
        docs = []
    else:
        web_data = ""

        # rerank retrieved chunks
        docs = rerank(query, retrieved_docs)

    # debugging retrieval
    print("\nRetrieved Chunks:\n")
    for i, d in enumerate(docs):
        print(f"\nChunk {i+1}")
        print(d.page_content[:300])
        print("-" * 50)

    context = "\n".join([d.page_content for d in docs])
    context = context[:5000]

    prompt = build_prompt(context, web_data, query)

    response = llm.invoke(prompt)

    print("\nAI:", response.content)

    print("\nSources:")
    for d in docs:
        print(d.metadata.get("source"), "page", d.metadata.get("page"))