from rag import answer

while True:
    question = input("Question (or 'quit'): ").strip()
    if question.lower() == "quit":
        break
    reply, sources = answer(question)
    print(reply)
    print()
    for n, p in enumerate(sources, start=1):
        print(f"[{n}] {p['score']:.2f} {p['title']} ({p['year']}) {p['id']}")
    print()
