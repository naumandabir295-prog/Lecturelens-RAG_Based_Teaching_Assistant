# LectureLens: LectureLens: RAG Based Teaching Assistant (for MIT 6.7960 Deep Learning)

Ask a question about the course and get an answer grounded in the lectures, with the **lecture number and timestamp** of each source. If the lectures don't cover the question, it says so instead of guessing.

Built on 10 lectures of [MIT 6.7960 Deep Learning (Fall 2024)](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/).

## How it works

```
video -> mp3 -> Whisper large-v2 (timestamped segments)
      -> merge into ~45 s chunks (1-segment overlap) -> 1,124 chunks
      -> BGE-small embeddings (fastembed, CPU)
      -> cosine-similarity retrieval (top 5)
      -> LLM (gpt-oss-120b via Groq) answers only from the retrieved excerpts,
         cites lecture + timestamp, and declines if the answer isn't there
```

## Evaluation

41 hand-written questions (`eval_questions.csv`): 35 answerable across all 10 lectures (factual, conceptual, numeric, cross-lecture) and 6 unanswerable (3 near-miss topics, 3 off-topic). Questions are split into dev and test sets.

### Retrieval (35 answerable questions)

| Metric | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| Correct lecture retrieved | 0.94 | 1.00 | 1.00 | 0.97 |
| Correct lecture + expected keywords | 0.83 | 0.97 | 0.97 | 0.89 |

### Answer quality (all 41 questions)

Each answer was graded against key facts taken from the official lecture transcripts (`eval_graded.csv`).

| Result | Count |
|---|---|
| Answerable questions: fully correct | 33 / 35 (94%) |
| Answerable questions: partially correct | 2 / 35 (6%) |
| Answerable questions: incorrect | 0 / 35 |
| Answerable questions wrongly refused | 0 / 35 |
| Unanswerable questions correctly declined | 6 / 6 |
| Test split only: fully correct / correctly declined | 17 / 17 and 3 / 3 |

Latency and cost (Groq free tier, gpt-oss-120b): mean 1.4 s per answer (max 3.3 s), about 1,400 tokens per answer.


### Limitations of this evaluation

- I wrote the questions from the transcripts, so their wording is close to the lectures; real users' phrasing may score lower.
- The sample is small (35 answerable, 6 unanswerable), so treat the percentages as indicative, not precise.
- Answers were graded against key facts I extracted from the transcripts, with AI assistance, not by independent human annotators. Some answers add small details (for example a technical term) that I could not confirm were in the retrieved excerpt; I counted answers correct when the core facts matched.
- Lecture-level hits are a fairly easy test with only 10 lectures; the keyword-level numbers are a stricter proxy.
- Cited timestamps match retrieved chunks; I have not verified every claim against the video.

## Setup

1. Install Python 3.10+ (and ffmpeg if you convert video to audio).
2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Copy and add your free API key.
4. Download the lecture videos yourself from MIT OCW (they are not included in this repo).

## Usage

```
python process_video.py        # video -> mp3
# transcribe with Whisper large-v2 (Colab GPU) -> jsons/
python merge_chunks.py         # jsons/ -> chunks/
python preprocess_json.py      # chunks/ -> embeddings.joblib
python process_incoming.py     # ask questions in a loop
```

## Roadmap

- Hybrid search (BM25 + embeddings) and a reranker to fix short-query misses
- Chunk-size comparison (30 / 45 / 90 s) and bge-small vs bge-m3
- Clickable timestamp links and a Streamlit demo
- Public deployment with caching and rate limiting

## Tech stack

Python, OpenAI Whisper, fastembed (BAAI/bge-small-en-v1.5), NumPy, pandas, Groq API (openai/gpt-oss-120b).

## Attribution

Lecture content is from MIT OpenCourseWare, 6.7960 Deep Learning, Fall 2024, licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This project is
non-commercial and not affiliated with or endorsed by MIT. No course audio, video or
transcripts are included in this repository.
