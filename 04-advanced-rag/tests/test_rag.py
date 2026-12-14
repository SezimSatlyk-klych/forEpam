from types import SimpleNamespace

from chessrag.embeddings import EmbeddingClient
from chessrag.rag import RagPipeline, build_messages
from chessrag.store import SearchHit


def hit(title="Lucena Position", score=0.82):
    return SearchHit("endgame-lucena-position", title, "endgame", "intermediate", None, "src", 0,
                     f"{title}\n\nBuild a bridge: rook to the 4th rank.", score)


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_one(self, text):
        self.calls.append(text)
        return [0.1, 0.2, 0.3]


class FakeStore:
    def __init__(self, hits):
        self.hits, self.kwargs = hits, None

    def search(self, vector, **kwargs):
        self.kwargs = kwargs
        return self.hits


class FakeLLM:
    def __init__(self):
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return "Use the bridge [1]."


def test_build_messages_puts_context_and_question_in_one_window():
    msgs = build_messages("How to win Lucena?", [hit()])
    assert msgs[0]["role"] == "system" and "Cite" in msgs[0]["content"]
    user = msgs[-1]["content"]
    assert "CONTEXT:" in user and "[1] source: Lucena Position" in user and "QUESTION:\nHow to win Lucena?" in user


def test_build_messages_without_hits_says_so():
    assert "no relevant documents" in build_messages("q", [])[-1]["content"]


def test_build_messages_without_rag_has_no_context():
    msgs = build_messages("q", [hit()], use_rag=False)
    assert msgs[-1]["content"] == "q" and "CONTEXT" not in msgs[0]["content"]


def test_history_is_trimmed():
    history = [{"role": "user", "content": str(i)} for i in range(20)]
    assert len(build_messages("q", [], history)) == 1 + 6 + 1


def test_pipeline_embeds_question_searches_and_calls_llm():
    embedder, store, llm = FakeEmbedder(), FakeStore([hit()]), FakeLLM()
    result = RagPipeline(embedder, store, llm, top_k=3, min_score=0.4).answer("Lucena?", category="endgame")
    assert embedder.calls == ["Lucena?"]
    assert store.kwargs == {"top_k": 3, "category": "endgame", "level": None, "min_score": 0.4}
    assert result.answer == "Use the bridge [1]." and result.hits[0].title == "Lucena Position"
    assert "Build a bridge" in llm.messages[-1]["content"]


def test_pipeline_without_rag_skips_retrieval():
    embedder, llm = FakeEmbedder(), FakeLLM()
    result = RagPipeline(embedder, FakeStore([hit()]), llm).answer("q", use_rag=False)
    assert embedder.calls == [] and result.hits == []


def test_embedding_client_batches_and_checks_dimension():
    class FakeEmbeddingsAPI:
        def __init__(self):
            self.batches = []

        def create(self, model, input, **kwargs):
            self.batches.append(input)
            return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[0.0] * 4) for i in range(len(input))])

    api = FakeEmbeddingsAPI()
    settings = SimpleNamespace(embedding_model="m", embedding_dim=4, embedding_send_dimensions=False,
                               embedding_query_prefix="", embedding_doc_prefix="")
    client = EmbeddingClient(settings, client=SimpleNamespace(embeddings=api), batch_size=2)
    assert len(client.embed(["a", "b", "c"])) == 3
    assert api.batches == [["a", "b"], ["c"]]

    bad = EmbeddingClient(SimpleNamespace(embedding_model="m", embedding_dim=8, embedding_send_dimensions=False,
                               embedding_query_prefix="", embedding_doc_prefix=""),
                          client=SimpleNamespace(embeddings=api))
    try:
        bad.embed(["a"])
    except ValueError as exc:
        assert "EMBEDDING_DIM" in str(exc)
    else:
        raise AssertionError("dimension mismatch not detected")
