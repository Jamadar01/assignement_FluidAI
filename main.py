from pathlib import Path

from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv
app = FastAPI(title="Question Answering API")
load_dotenv()  
client = OpenAI()


class Ask(BaseModel):
    question: str = Field(..., min_length=1)


DOCS_FILE = Path(__file__).parent / "foodie_docs.txt"

doc_chunks = [c.strip() for c in DOCS_FILE.read_text(encoding="utf-8").split("\n\n") if c.strip()]
chunk_embeddings = [] 


def embed(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in response.data]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    print("Calculating cosine similarity")
    return dot / (norm_a * norm_b)


def retrieve_chunks(question, top_k=3):
    global chunk_embeddings
    if not chunk_embeddings:
        chunk_embeddings = embed(doc_chunks)
        print("chunk embedding")
    question_embedding = embed([question])[0]
    print("Question embedding")
    scored = [
        (cosine_similarity(question_embedding, chunk_emb), chunk)
        for chunk_emb, chunk in zip(chunk_embeddings, doc_chunks)
    ]
    scored.sort(reverse=True, key=lambda pair: pair[0])
    return [chunk for _, chunk in scored[:top_k]]


@app.post("/ask-foodie")
def ask_foodie(body: Ask):
    try:
        context_chunks = retrieve_chunks(body.question)
        print("Retrieved context chunks:", context_chunks)
        context = "\n\n".join(context_chunks)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Foodie's customer support assistant. Answer the question "
                        "using ONLY the context below. If the answer is not in the context, "
                        "say you don't have that information.\n\nContext:\n" + context
                    ),
                },
                {"role": "user", "content": body.question},
            ],
        )
        answer = response.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG request failed: {e}")

    return {"question": body.question, "answer": answer, "sources": context_chunks}


@app.post("/ask")
def ask(body: Ask):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer the user's question clearly and concisely."},
                {"role": "user", "content": body.question},
            ],
        )
        print("responding...")
        answer = response.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI request failed: {e}")

    return {"question": body.question, "answer": answer}
