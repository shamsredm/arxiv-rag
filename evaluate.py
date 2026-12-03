import random
import ollama
from rag import papers, retrieve

random.seed(0)
sample = random.sample(papers, 20)

hits = 0
for p in sample:
    prompt = (
        "Write one specific question that can be answered using only this abstract. "
        "Do not copy phrases from the abstract. Reply with the question only.\n\n"
        f"Abstract: {p['abstract']}"
    )
    reply = ollama.chat(model="llama3.2", messages=[
                        {"role": "user", "content": prompt}])
    question = reply["message"]["content"].strip()
    found = [r["id"] for r in retrieve(question, k=3)]
    hit = p["id"] in found
    hits += hit
    print(hit, question)

print(hits, "of", len(sample))
