import os
import numpy as np
import joblib
from dotenv import load_dotenv
from fastembed import TextEmbedding
from openai import OpenAI, RateLimitError

load_dotenv()
client = OpenAI(base_url="https://api.groq.com/openai/v1",
                api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-120b"
TOP_K = 5

embedder = TextEmbedding("BAAI/bge-small-en-v1.5")   # same model used for the chunks

def create_embedding(text_list):
    return [e.tolist() for e in embedder.embed(text_list)]

def fmt_time(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

SYSTEM = """You are a teaching assistant for MIT 6.7960 Deep Learning (Fall 2024).
You are given excerpts from lecture transcripts, each labelled with lecture number, title and timestamp.
Rules:
- Answer ONLY from the excerpts. Do not use outside knowledge.
- Explain in a clear, friendly way, then tell the student which lecture and timestamp to watch.
- If the excerpts do not contain the answer, say you couldn't find it in the lectures.
- If the question is unrelated to the course, say you can only answer questions about this course.
- Don't mention the excerpt format."""

df = joblib.load("embeddings.joblib")
embs = np.vstack(df["embedding"].values)

def ask(question):
    q = np.array(create_embedding([question])[0])
    sims = embs @ q / (np.linalg.norm(embs, axis=1) * np.linalg.norm(q))
    top_idx = sims.argsort()[::-1][:TOP_K]
    top = df.iloc[top_idx]

    print("\nRetrieved chunks:")
    for score, r in zip(sims[top_idx], top.itertuples()):
        print(f"  {score:.3f}  Lecture {r.number} @ {fmt_time(r.start)}  {r.title}")

    context = "\n\n".join(
        f"[Lecture {r.number}: {r.title} | {fmt_time(r.start)}-{fmt_time(r.end)}]\n{r.text}"
        for r in top.itertuples()
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
            ],
        )
        answer = resp.choices[0].message.content
    except RateLimitError:
        answer = "Free-tier rate limit reached. Please wait a minute and try again."

    print("\n" + answer + "\n")
    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(answer)

print("Ready. Type a question, or 'quit' to exit.")
while True:
    question = input("\nAsk a question: ").strip()
    if question.lower() in ("quit", "exit", "q"):
        break
    if question:
        ask(question) 