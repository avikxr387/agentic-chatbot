def generate_queries(llm, query):

    prompt = f"""
Generate three different search queries for retrieving
relevant information from a document.

User question: {query}

Queries:
1.
2.
3.
"""

    response = llm.invoke(prompt).content

    lines = response.split("\n")

    queries = [q.strip("123. ") for q in lines if q.strip()]

    return queries[:3]