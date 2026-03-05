import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, CSVLoader
from pypdf import PdfReader


def load_pdf_fallback(path):
    """Fallback loader for problematic PDFs"""
    documents = []

    try:
        reader = PdfReader(path)

        for i, page in enumerate(reader.pages):
            text = page.extract_text()

            if text and text.strip():
                documents.append({
                    "page_content": text,
                    "metadata": {
                        "source": path,
                        "page": i
                    }
                })

    except Exception as e:
        print(f"Fallback PDF parsing failed: {e}")

    return documents


def load_documents(folder):

    documents = []

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        print(f"Loading: {file}")

        try:

            if file.endswith(".pdf"):

                try:
                    loader = PyPDFLoader(path)
                    docs = loader.load()
                    documents.extend(docs)

                except Exception as e:
                    print("PyPDFLoader failed. Using fallback parser...")
                    documents.extend(load_pdf_fallback(path))


            elif file.endswith(".docx"):

                loader = Docx2txtLoader(path)
                documents.extend(loader.load())


            elif file.endswith(".csv"):

                loader = CSVLoader(file_path=path)
                documents.extend(loader.load())


            else:
                print(f"Skipping unsupported file: {file}")

        except Exception as e:
            print(f"Error loading {file}: {e}")

    print("\nTotal pages loaded:", len(documents))

    return documents