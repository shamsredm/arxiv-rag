# arXiv RAG Chatbot

A retrieval-augmented chatbot that answers questions about transfer learning using 300 arXiv abstracts. It runs entirely on a local machine: sentence embeddings find the most relevant abstracts, and a small local language model (Llama 3.2, 3B, through Ollama) writes an answer from them and cites its sources.

## How it works

1. **Collect:** `fetch_all.py` downloads the 300 most relevant arXiv results for "transfer learning" (title, year, abstract, link) and saves them to `papers.json`.
2. **Embed:** each abstract is turned into a 384-number vector with the `all-MiniLM-L6-v2` sentence-transformers model. Each abstract is short enough to be a single chunk, so no splitting is needed.
3. **Retrieve:** the question is embedded the same way, and the three abstracts with the highest cosine similarity are returned, along with their similarity scores.
4. **Filter:** if the best score is below 0.3, the chatbot says nothing in the collection is relevant and does not call the language model.
5. **Answer:** the retrieved abstracts are numbered and placed in a prompt that asks the model to answer from them, cite them as [1], [2], [3], and ignore irrelevant ones. The sources are printed with links under the answer.

## Results

**Retrieval test.** I took 20 random abstracts, asked the language model to write one question for each, and checked whether the right abstract came back in the top 3. **18 of 20 were found.** The two misses were questions too generic to identify any single paper (for example, asking for the name of the code repository for "the proposed framework"). This test is optimistic: the generated questions often contain rare terms taken from the abstract (such as "Hadron Calorimeter" or "sEMG"), which are easy for an embedding model to match, and 20 questions is a small sample.

**Score cutoff.** Similarity scores separated off-topic from on-topic questions in my tests:

| Question type | Top score |
|---|---|
| Off-topic ("capital of France", "how to cook pasta") | 0.12 - 0.20 |
| Related field, not in the collection ("who invented the transformer") | 0.18 |
| Specific on-topic questions | about 0.50 - 0.56 |
| Short, vague on-topic questions ("What is fine-tuning?", "Negative transfer") | passed the 0.3 cutoff |

A cutoff of 0.3 blocked all the off-topic questions and none of the on-topic ones I tried. It is based on a handful of questions, so it should be rechecked with more.

## Limitations

- **The small model over-reaches.** It tends to be too literal or too loose. With my first prompt it refused a question the abstracts did answer; after I changed the prompt to allow paraphrase, it answered it, but it dropped a condition from one abstract (transfer learning helped with 50 images only when images from the same part of the body were available). On another question it read the phrase "to the best of our knowledge" as evidence that the field is new, which the text does not support. Always check the cited abstracts.
- **The cutoff only blocks off-topic questions.** A question on a related subject the collection doesn't cover (for example the history of transfer learning) still retrieves abstracts with moderate scores, so the model has to decline on its own, and a 3B model does that unreliably.
- **The hit-rate test measures retrieval only.** I checked answer quality by reading a few answers against their abstracts, not with a systematic test.
- The collection is the top 300 results for one search phrase, so it is skewed toward papers that mention "transfer learning" prominently.

## What I learned

Retrieval and generation fail in different ways, so they need separate checks: the search can return the right abstract while the model still answers badly, and a hit rate of 18 out of 20 hid that. Changing the prompt fixed one problem (refusing answerable questions) but could have created another (answering unanswerable ones), so I re-ran both kinds of question after every change. Similarity scores turned out to be a useful tool for deciding when not to call the model at all.

## How to run

1. Install the Python dependencies: `pip install -r requirements.txt`
2. Install [Ollama](https://ollama.com) and download the model: `ollama pull llama3.2`
3. `papers.json` is included, so you can skip fetching. To rebuild it, run `python fetch_all.py` (arXiv asks for no more than one request every three seconds; the `arxiv` package handles this). The results may differ slightly from mine, because arXiv's ranking changes over time.
4. Chat: `python chat.py`
5. Run the retrieval test: `python evaluate.py`

## Data and credits

- Abstracts and metadata come from arXiv through its public API. arXiv releases this metadata under CC0 and asks API users to follow its rate limits. Each paper's full text has its own licence, and no full texts are included here.
- Embeddings: `all-MiniLM-L6-v2` from sentence-transformers.
- Language model: Llama 3.2 (3B) run locally through Ollama; check the model's licence before building on it.
