def rewrite_query(llm, query):

    prompt = f"""
Rewrite the following user question into a clear search query
that will help retrieve relevant information from a document.

User question:
{query}

Improved search query:
"""

    response = llm.invoke(prompt)

    return response.content.strip()