import os, json

SRC, DST = "jsons", "chunks"
MAX_SECONDS = 45   # target chunk length, try 30-60
OVERLAP = 1        # segments shared between neighbouring chunks
os.makedirs(DST, exist_ok=True)

for fname in sorted(os.listdir(SRC)):
    if not fname.endswith(".json"):
        continue
    with open(f"{SRC}/{fname}", encoding="utf-8") as f:
        segs = json.load(f)["chunks"]

    merged, i = [], 0
    while i < len(segs):
        j = i
        while j < len(segs) and segs[j]["end"] - segs[i]["start"] <= MAX_SECONDS:
            j += 1
        j = max(j, i + 1)                      # always take at least one segment
        group = segs[i:j]
        merged.append({
            "number": group[0]["number"],
            "title": group[0]["title"],
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "text": " ".join(s["text"] for s in group),
        })
        if j >= len(segs):
            break
        i = max(j - OVERLAP, i + 1)

    with open(f"{DST}/{fname}", "w", encoding="utf-8") as f:
        json.dump({"chunks": merged}, f, ensure_ascii=False)
    print(fname, len(segs), "->", len(merged), "chunks")