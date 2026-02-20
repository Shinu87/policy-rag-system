# AI Engineer Intern – RAG Policy Assistant

## Overview

This project implements a Retrieval-Augmented Generation (RAG) system that answers questions based on company policy documents (Refund, Cancellation, and Shipping policies).

The assistant:

- Retrieves relevant policy content using semantic search
- Generates grounded answers using Gemini
- Avoids hallucinations
- Returns structured JSON output with source citations

The focus of this project is prompt engineering, retrieval quality, and evaluation — not UI.

---

# Setup Instructions

## 1. Clone the repository

```bash
git clone https://github.com/Shinu87/policy-rag-system.git
cd rag-policy-assistant
```

## 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Add API Key

Create a `.env` file in the root directory:

```
GOOGLE_API_KEY=your_api_key_here
```

## 5. Run the application

```bash
python main.py
```

The assistant runs in CLI mode.
Type `exit` to quit.

---

# Architecture Overview

The system follows a standard Retrieval-Augmented Generation pipeline:

```
User Question
      ↓
Embedding Generation (Google Embeddings)
      ↓
FAISS Vector Store (Top-K Retrieval)
      ↓
Manual Cosine Similarity Reranking
      ↓
LLM with Strict Prompt (Gemini)
      ↓
Structured JSON Output + Source Attribution
```

---

## Chunking Strategy

- Chunk size: 500 characters
- Overlap: 100 characters

This size balances:

- Semantic completeness (keeping policy meaning intact)
- Retrieval precision (smaller chunks improve relevance scoring)

Smaller chunks risk fragmentation, while larger chunks reduce retrieval specificity.

---

# RAG Pipeline Details

1. Documents are loaded and split into overlapping chunks.
2. Each chunk is embedded using Google embeddings.
3. FAISS stores the embeddings for fast similarity search.
4. Top-K relevant chunks are retrieved.
5. A manual cosine similarity reranking step selects the most relevant chunk.
6. The selected context is passed to Gemini with a strict grounding prompt.
7. The output is returned in structured JSON format with source attribution.

---

# Prompt Engineering

## Initial Prompt (v1)

The initial version instructed the model to:

- Answer using provided context
- Return structured JSON

### Issue Observed

- Occasional hallucinated source names
- Inconsistent formatting (markdown wrapping)

---

## Improved Prompt (v2)

Enhancements:

- Explicit instruction to answer ONLY from retrieved context
- Clear fallback response for missing information
- Strict JSON-only output requirement
- Removal of example source filenames to prevent copying

### Result

- Reduced hallucination
- Clean and consistent structured output
- Improved grounding behavior

---

# Evaluation

A small evaluation set was created to test:

- Answerable questions
- Partially answerable questions
- Unanswerable questions

| Question                                      | Expected Behavior           | Result                                     |
| --------------------------------------------- | --------------------------- | ------------------------------------------ |
| What is the refund window?                    | 30-day refund policy        | ✅                                         |
| What is the cancellation policy?              | 12-hour cancellation window | ✅                                         |
| How long does shipping take?                  | 3–5 days domestic           | ✅                                         |
| Do you offer international refunds?           | Not available               | ✅                                         |
| How many days do I have to get my money back? | Processing time response    | ⚠️ (Ambiguous phrasing handled reasonably) |

---

## Evaluation Criteria

- Accuracy
- Hallucination avoidance
- Answer clarity
- Proper source attribution

The system successfully avoided hallucinations and consistently returned grounded answers.

---

# Edge Case Handling

The system explicitly handles:

- Questions outside the knowledge base
- Situations where no relevant documents are retrieved

If no relevant context is found, the system returns:

```
"The information is not available in the provided documents."
```

Sources are cleared when fallback is triggered.

---

# Trade-offs

- Used simple cosine reranking instead of cross-encoder (keeps system lightweight and fast).
- Selected top-1 document after reranking to improve citation precision.
- Manual evaluation instead of automated benchmarking.

These decisions prioritize clarity, simplicity, and interpretability within the time constraint.

---

# Improvements With More Time

If extended further, I would:

- Implement cross-encoder reranking for improved retrieval precision
- Add confidence scoring
- Add automated evaluation metrics
- Deploy as a FastAPI service
- Implement chunk-level citation spans
- Add basic logging/tracing for debugging

---

# What I’m Most Proud Of

I’m most proud of implementing a clean reranking step and designing a strict prompt that minimizes hallucinations while enforcing structured JSON output with source grounding.

---

# Next Improvement

I would experiment with cross-encoder reranking to further reduce document overlap and improve citation precision.

---

# Tech Stack

- Python
- LangChain
- Google Gemini
- FAISS
- NumPy

---

```
# Sample Execution & Evaluation Output
```

---

# Sample Execution & Evaluation Output

Below is a sample run of the system demonstrating grounded responses and correct source attribution.

---

### Question 1: What is the refund window?

```json
{
  "answer": "Customers may request a refund within 30 days of purchase.",
  "sources": ["refund_policy.txt"]
}
```

✔ Correctly retrieved refund policy
✔ Accurate grounding
✔ Proper single-source citation

---

### Question 2: What is the cancellation time limit after placing an order?

```json
{
  "answer": "Orders may be cancelled within 12 hours of placement.",
  "sources": ["cancellation_policy.txt"]
}
```

✔ Correct cancellation window
✔ Correct source attribution

---

### Question 3: How long does international shipping take?

```json
{
  "answer": "Delivery for international shipping takes 7–14 business days.",
  "sources": ["shipping_policy.txt"]
}
```

✔ Correct international shipping duration
✔ Proper grounding

---

### Question 4: Can I cancel my order after it has been shipped?

```json
{
  "answer": "• Orders that have already been shipped cannot be cancelled.",
  "sources": ["cancellation_policy.txt"]
}
```

✔ Correct restriction identified
✔ Proper source citation

---

### Question 5: How long does it take to receive my refund?

```json
{
  "answer": "Refunds are processed within 5–7 business days after approval.",
  "sources": ["refund_policy.txt"]
}
```

✔ Correct processing time
✔ Accurate source grounding

---

## Evaluation Summary

The system successfully:

- Retrieved semantically relevant documents
- Avoided hallucinations
- Returned structured JSON output
- Provided accurate and grounded answers
- Correctly handled policy-specific distinctions (refund eligibility vs processing time)

These results demonstrate reliable retrieval performance and effective prompt grounding.

---

