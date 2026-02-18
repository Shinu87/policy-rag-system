import os
import json
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

# =========================
# CONFIG
# =========================

DATA_FOLDER = "data"
CHUNK_SIZE = 600
OVERLAP = 100
TOP_K = 5
RERANK_TOP_K = 2
SIMILARITY_THRESHOLD = 0.5

# Ensure API key is set:
# export GOOGLE_API_KEY="your_key"

# =========================
# STEP 1: LOAD DOCUMENTS
# =========================

def load_documents(folder):
    documents = []
    for file in os.listdir(folder):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(folder, file))
            docs = loader.load()

            # Add filename as metadata
            for doc in docs:
                doc.metadata["source"] = file

            documents.extend(docs)

    return documents


# =========================
# STEP 2: CHUNKING
# =========================

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=OVERLAP,
    )
    return text_splitter.split_documents(documents)


# =========================
# STEP 3: BUILD VECTOR STORE
# =========================

def build_vectorstore(documents):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore, embeddings


# =========================
# STEP 4: RETRIEVAL + SIMPLE RERANKING
# =========================
def retrieve_and_rerank(query, vectorstore, embeddings):
    # Step 1: Initial retrieval
    retrieved_docs = vectorstore.similarity_search(query, k=TOP_K)

    if not retrieved_docs:
        return [], []

    # Step 2: Embed query
    query_embedding = embeddings.embed_query(query)

    scored_docs = []

    # Step 3: Compute cosine similarity for each document
    for doc in retrieved_docs:
        doc_embedding = embeddings.embed_query(doc.page_content)
        similarity = cosine_similarity(query_embedding, doc_embedding)
        scored_docs.append((doc, similarity))

    # Step 4: Sort documents by similarity (descending)
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    # Step 5: Adaptive filtering (keep docs within 90% of best score)
# Keep only the highest scoring document
    final_docs = [scored_docs[0][0]]


    # Step 6: Extract unique source filenames
    sources = list(set(
        doc.metadata.get("source", "unknown")
        for doc in final_docs
    ))

    return final_docs, sources



def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# =========================
# STEP 5: GENERATE ANSWER (JSON FORMAT)
# =========================
def generate_answer(query, docs, sources):

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt_template = """
    You are a company policy assistant.

    STRICT RULES:
    1. Answer ONLY from the provided context.
    2. If information is missing, respond with:
    "The information is not available in the provided documents."
    3. Do not use outside knowledge.
    4. Return ONLY valid JSON. Do NOT wrap in markdown.
    5. Do NOT invent source names.

    Context:
    {context}

    Question:
    {question}

    Return output strictly in this JSON format:

    {{
    "answer": "Bullet point explanation here"
    }}
    """


    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    formatted_prompt = prompt.format(
        context=context,
        question=query,
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
    )

    response = llm.invoke(formatted_prompt)

    content = response.content.strip()

    # Remove markdown code blocks if present
    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(content)
    except:
        parsed = {
            "answer": content
        }
    
 

    # Inject real sources from retrieval
    parsed["sources"] = sources
    if "not available" in parsed["answer"].lower():
            parsed["sources"] = []

    return parsed


# =========================
# MAIN
# =========================

def main():
    print("Building Advanced RAG System...\n")

    documents = load_documents(DATA_FOLDER)
    split_docs = split_documents(documents)
    vectorstore, embeddings = build_vectorstore(split_docs)

    print("Advanced RAG Policy Assistant (LangChain + Gemini)")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ")

        if question.lower() == "exit":
            break

        docs, sources = retrieve_and_rerank(
            question, vectorstore, embeddings
        )

        if not docs:
            print(json.dumps({
                "answer": "The information is not available in the provided documents.",
                "sources": []
            }, indent=2))
            print("\n")
            continue

        result = generate_answer(question, docs, sources)

        print("\n--- JSON Response ---\n")
        print(json.dumps(result, indent=2))
        print("\n")


if __name__ == "__main__":
    main()
