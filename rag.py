import json
import ollama
from sentence_transformers import SentenceTransformer, util

with open("papers.json", encoding="utf-8") as f:
    papers = json.load(f)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
abstract_embeddings = embedder.encode([p["abstract"] for p in papers])


def retrieve(question, k=3):
    scores = util.cos_sim(embedder.encode(question), abstract_embeddings)[0]
    top = scores.topk(k)
    return [dict(papers[i.item()], score=s.item()) for s, i in zip(top.values, top.indices)]


MIN_SCORE = 0.3


def answer(question):
    sources = retrieve(question)
    if sources[0]["score"] < MIN_SCORE:
        message = f"None of the abstracts in the collection are relevant to this question (best match score {sources[0]['score']:.2f})."
        return message, []
    context = "\n\n".join(
        f"[{n}] {p['title']}\n{p['abstract']}" for n, p in enumerate(sources, start=1)
    )
    prompt = (
        "Use the abstracts below to answer the question. "
        "Summarise what they say that is relevant, even if they do not state the answer "
        "in the same words as the question. "
        "Ignore any abstract that is not relevant to the question, "
        "and do not draw conclusions that the abstracts do not support. "
        "Cite the abstracts you use as [1], [2], [3]. "
        "Only say the abstracts do not contain the answer if none of them is relevant to the question.\n\n"
        f"Abstracts:\n{context}\n\nQuestion: {question}"
    )

    response = ollama.chat(model="llama3.2", messages=[
                           {"role": "user", "content": prompt}])
    return response["message"]["content"], sources


if __name__ == "__main__":
    question = "How can a pre-trained network help when there is little data?"
    reply, sources = answer(question)
    print(reply)
    print()
    for n, p in enumerate(sources, start=1):
        print(f"[{n}] {p['title']} ({p['year']})")
