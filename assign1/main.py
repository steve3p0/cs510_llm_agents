import os
import orjson
import dspy
from dspy.utils import download
from sentence_transformers import SentenceTransformer

# Assignment 1
def main():
    # ----------------------------
    # 1. Configure DSPy LM
    # ----------------------------
    # You can switch models later; this is fine for baseline
    dspy.configure(
        lm=dspy.LM("openai/gpt-4o-mini")
    )

    # ----------------------------
    # 2. Download Tech corpus
    # ----------------------------
    corpus_path = "ragqa_arena_tech_corpus.jsonl"

    if not os.path.exists(corpus_path):
        download(
            "https://huggingface.co/dspy/cache/resolve/main/"
            "ragqa_arena_tech_corpus.jsonl"
        )

    max_characters = 6000
    top_k = 5

    with open(corpus_path, "rb") as f:
        corpus = [
            orjson.loads(line)["text"][:max_characters]
            for line in f
        ]

    print(f"Loaded {len(corpus)} documents.")

    # ----------------------------
    # 3. Local embedder (no API cost)
    # ----------------------------
    model = SentenceTransformer(
        "sentence-transformers/static-retrieval-mrl-en-v1",
        device="cpu"
    )

    embedder = dspy.Embedder(model.encode)

    search = dspy.retrievers.Embeddings(
        embedder=embedder,
        corpus=corpus,
        k=top_k,
    )

    # ----------------------------
    # 4. RAG module
    # ----------------------------
    class RAG(dspy.Module):
        def __init__(self):
            super().__init__()
            self.respond = dspy.ChainOfThought(
                "context, question -> response"
            )

        def forward(self, question: str):
            context = search(question).passages
            return self.respond(
                context=context,
                question=question
            )

    rag = RAG()

    # ----------------------------
    # 5. Test query
    # ----------------------------
    question = "what are high memory and low memory on linux?"
    prediction = rag(question=question)

    print("\nQUESTION:")
    print(question)
    print("\nRESPONSE:")
    print(prediction.response)


if __name__ == "__main__":
    main()
