import os, json, joblib
import pandas as pd
from fastembed import TextEmbedding

model = TextEmbedding("BAAI/bge-small-en-v1.5")   # downloads about 130 MB the first time

records, chunk_id = [], 0
for fname in sorted(os.listdir("chunks")):
    if not fname.endswith(".json"):
        continue
    with open(f"chunks/{fname}", encoding="utf-8") as f:
        chunks = json.load(f)["chunks"]
    print("Embedding", fname, len(chunks), flush=True)

    embs = list(model.embed([c["text"] for c in chunks], batch_size=16))
    for c, e in zip(chunks, embs):
        c["chunk_id"] = chunk_id
        c["embedding"] = e.tolist()
        chunk_id += 1
        records.append(c)

df = pd.DataFrame.from_records(records)
joblib.dump(df, "embeddings.joblib")
print("saved", len(df), "chunks")