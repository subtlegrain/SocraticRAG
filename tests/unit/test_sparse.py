from socraticrag.retrieval.sparse import document_vector, query_vector, tokenize


def test_tokenize_drops_stopwords_and_stems() -> None:
    assert tokenize("The heads are attending") == ["head", "attend"]


def test_tokenize_keeps_devanagari() -> None:
    assert tokenize("ध्यान संयन्त्र") == ["ध्यान", "संयन्त्र"]


def test_bm25_saturates_term_frequency() -> None:
    one = document_vector("attention")
    many = document_vector("attention " * 20)
    assert many.values[0] > one.values[0]
    assert many.values[0] < 20 * one.values[0]


def test_query_vector_is_binary_and_deduplicated() -> None:
    vec = query_vector("softmax softmax scaling")
    assert len(vec.indices) == 2
    assert set(vec.values) == {1.0}
