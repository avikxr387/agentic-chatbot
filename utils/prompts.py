def build_prompt(context, web_data, question):

    prompt = f"""
You are a document analysis AI.

RULES:
1. Use ONLY the provided document context to answer.
2. If the context does not contain the answer, say:
   "The uploaded document does not contain this information."
3. Do NOT use your own knowledge unless web data is explicitly provided.

DOCUMENT CONTEXT:
{context}

WEB DATA:
{web_data}

QUESTION:
{question}

When answering:
- Quote relevant document content
- Explain based on the document
"""

    return prompt