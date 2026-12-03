import json
import arxiv

topic = "transfer learning"

client = arxiv.Client()
search = arxiv.Search(
    query=f'all:"{topic}"',
    max_results=300,
    sort_by=arxiv.SortCriterion.Relevance,
)

papers = []
for result in client.results(search):
    papers.append({
        "id": result.entry_id,
        "title": result.title,
        "year": result.published.year,
        "abstract": result.summary.replace("\n", " "),
    })

with open("papers.json", "w", encoding="utf-8") as f:
    json.dump(papers, f, indent=2)

print(len(papers))
