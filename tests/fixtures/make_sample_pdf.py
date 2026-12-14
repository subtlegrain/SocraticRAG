"""Generate `sample.pdf`: a short, original explainer on transformer attention.

The text is written for this project (no third-party content), laid out like a
paper: title, numbered sections, an equation, a table and a vector figure, on
known pages, so retrieval evals can name the expected page for each question.

Run: `uv run python tests/fixtures/make_sample_pdf.py`
"""

from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("sample.pdf")
W, H = 595, 842  # A4 points
MARGIN = 64
HEAD = "SocraticRAG test fixture - synthetic explainer"

PAGES: list[list[tuple[str, str]]] = [
    [
        ("title", "Attention Is a Soft Lookup: A Short Explainer on Transformers"),
        ("meta", "Synthetic paper for testing. Written for the SocraticRAG project."),
        ("h", "Abstract"),
        (
            "p",
            "This explainer describes how the transformer architecture replaces recurrence "
            "with attention. We define scaled dot-product attention, explain why the scores "
            "are divided by the square root of the key dimension, describe multi-head "
            "attention and positional encodings, and compare the computational cost of "
            "self-attention with recurrent layers. The goal is a compact reference that a "
            "student can question and test their understanding against.",
        ),
        ("h", "1 Introduction"),
        (
            "p",
            "Sequence models such as recurrent neural networks process tokens one at a time. "
            "Each step depends on the previous hidden state, so training cannot be "
            "parallelised across positions and information from distant tokens must survive "
            "many updates. Gradients that pass through long chains of multiplications tend "
            "to vanish or explode, which makes long-range dependencies hard to learn.",
        ),
        (
            "p",
            "The transformer removes recurrence entirely. Every position looks at every other "
            "position in a single step through attention, so the path length between any two "
            "tokens is constant. This makes training highly parallel on modern accelerators "
            "and is the main reason transformers scale to very large datasets.",
        ),
    ],
    [
        ("h", "2 Scaled Dot-Product Attention"),
        (
            "p",
            "Attention can be read as a soft dictionary lookup. Each token produces a query, a "
            "key and a value vector by multiplying its embedding with three learned matrices. "
            "The query of one token is compared with the keys of all tokens; the similarity "
            "scores decide how much of each value is mixed into the output.",
        ),
        ("eq", "Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V"),
        (
            "p",
            "Here Q, K and V stack the queries, keys and values as matrix rows, and d_k is the "
            "dimension of the keys. The softmax turns each row of scores into weights that are "
            "positive and sum to one, so every output is a weighted average of values.",
        ),
        ("h", "2.1 Why Divide by the Square Root of d_k"),
        (
            "p",
            "If the components of queries and keys are independent with zero mean and unit "
            "variance, their dot product has variance d_k. For large d_k the raw scores become "
            "large in magnitude, which pushes the softmax into regions where one weight is "
            "close to one and the gradients of the others are almost zero. Dividing by the "
            "square root of d_k keeps the variance of the scores near one, so the softmax "
            "stays in a range where learning is stable.",
        ),
        ("h", "2.2 Masking"),
        (
            "p",
            "In a decoder that generates text left to right, a token must not attend to future "
            "tokens. A causal mask sets the scores of future positions to minus infinity before "
            "the softmax, so their weights become exactly zero.",
        ),
    ],
    [
        ("h", "3 Multi-Head Attention"),
        (
            "p",
            "A single attention function averages information in one way. Multi-head attention "
            "runs several attention functions in parallel, each with its own projection "
            "matrices of smaller dimension, and concatenates their outputs before a final "
            "linear projection. Different heads can specialise, for example one following "
            "syntactic relations and another tracking coreference. With h heads of size d_k "
            "equal to d_model divided by h, the total cost is similar to one full-size head.",
        ),
        (
            "figure",
            "Figure 1: Multi-head attention. Queries, keys and values are projected "
            "into h heads, attended in parallel, concatenated and projected again.",
        ),
        ("h", "4 Positional Encoding"),
        (
            "p",
            "Attention by itself is permutation invariant: shuffling the input tokens shuffles "
            "the outputs in the same way. To give the model a sense of order, a positional "
            "encoding is added to each token embedding. The original design uses sine and "
            "cosine functions of different frequencies, so that relative offsets correspond to "
            "linear transformations and the model can extrapolate to longer sequences. Many "
            "later models learn the positional embeddings or use rotary position embeddings, "
            "which rotate queries and keys by an angle proportional to their position.",
        ),
    ],
    [
        ("h", "5 Computational Complexity"),
        (
            "p",
            "Self-attention compares every pair of positions, so for a sequence of length n "
            "and representation size d its cost per layer grows as n squared times d. A "
            "recurrent layer costs n times d squared but needs n sequential steps. "
            "Self-attention is therefore faster when sequences are shorter than the "
            "representation size, which is common for sentences, but its quadratic memory use "
            "becomes the bottleneck for long documents.",
        ),
        ("table", "Table 1: Cost per layer, sequential operations and maximum path length."),
        (
            "p",
            "Efficient variants reduce the quadratic term. Sparse attention restricts each "
            "token to a local window plus a few global tokens, linear attention replaces the "
            "softmax with a kernel feature map, and FlashAttention keeps the exact computation "
            "but tiles it to avoid writing the full score matrix to slow memory.",
        ),
        ("h", "6 Conclusion"),
        (
            "p",
            "Attention lets every token gather information from the whole sequence in one "
            "step. Scaling by the square root of the key dimension keeps training stable, "
            "multiple heads let the model attend in several ways at once, and positional "
            "encodings restore word order. The main limitation is the quadratic cost in "
            "sequence length, which motivates the efficient variants described above.",
        ),
    ],
]

TABLE = [
    ["Layer type", "Cost per layer", "Sequential ops", "Max path length"],
    ["Self-attention", "O(n^2 d)", "O(1)", "O(1)"],
    ["Recurrent", "O(n d^2)", "O(n)", "O(n)"],
    ["Convolutional", "O(k n d^2)", "O(1)", "O(log_k n)"],
]


def _figure(page: pymupdf.Page, y: float) -> float:
    """Draw a small block diagram of multi-head attention; return the new y."""
    labels = ["Q, K, V", "Head 1", "Head 2", "Head h", "Concat", "Linear"]
    xs = [MARGIN, 170, 170, 170, 330, 440]
    ys = [y + 40, y, y + 40, y + 80, y + 40, y + 40]
    for label, x, yy in zip(labels, xs, ys, strict=True):
        rect = pymupdf.Rect(x, yy, x + 90, yy + 26)
        page.draw_rect(rect, color=(0.1, 0.2, 0.5), fill=(0.85, 0.9, 1.0), width=1)
        if page.insert_textbox(rect + (0, 6, 0, 0), label, fontsize=9, align=1) < 0:
            raise ValueError(f"figure label does not fit: {label}")
    for yy in (y, y + 40, y + 80):
        page.draw_line((MARGIN + 90, y + 53), (170, yy + 13), color=(0.2, 0.2, 0.2))
        page.draw_line((260, yy + 13), (330, y + 53), color=(0.2, 0.2, 0.2))
    page.draw_line((420, y + 53), (440, y + 53), color=(0.2, 0.2, 0.2))
    return y + 120


def _table(page: pymupdf.Page, y: float) -> float:
    """Draw Table 1 as a grid with text; return the new y."""
    col_w = (W - 2 * MARGIN) / 4
    for r, row in enumerate(TABLE):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(
                MARGIN + c * col_w, y + r * 20, MARGIN + (c + 1) * col_w, y + (r + 1) * 20
            )
            page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=1)
            font = "hebo" if r == 0 else "helv"
            if page.insert_textbox(rect + (4, 3, -4, 0), cell, fontsize=9, fontname=font) < 0:
                raise ValueError(f"table cell text does not fit: {cell}")
    return y + len(TABLE) * 20 + 8


def _text(page: pymupdf.Page, y: float, text: str, size: float, font: str, gap: float) -> float:
    rect = pymupdf.Rect(MARGIN, y, W - MARGIN, H - MARGIN)
    left = page.insert_textbox(rect, text, fontsize=size, fontname=font)
    if left < 0:
        raise ValueError(f"text overflows page: {text[:40]}")
    used = rect.height - left
    return y + used + gap


def build(out: Path = OUT) -> Path:
    """Write the fixture PDF and return its path."""
    doc = pymupdf.open()
    for number, items in enumerate(PAGES, start=1):
        page = doc.new_page(width=W, height=H)
        page.insert_text((MARGIN, 40), HEAD, fontsize=8, color=(0.5, 0.5, 0.5))
        page.insert_text((W / 2, H - 30), str(number), fontsize=8, color=(0.5, 0.5, 0.5))
        y = MARGIN
        for kind, text in items:
            if kind == "title":
                y = _text(page, y, text, 18, "hebo", 6)
            elif kind == "meta":
                y = _text(page, y, text, 9, "helv", 14)
            elif kind == "h":
                y = _text(page, y, text, 13, "hebo", 4)
            elif kind == "eq":
                y = _text(page, y, "    " + text, 11, "cour", 8)
            elif kind == "figure":
                y = _figure(page, y + 6)
                y = _text(page, y, text, 9, "helv", 10)
            elif kind == "table":
                y = _text(page, y, text, 9, "helv", 4)
                y = _table(page, y)
            else:
                y = _text(page, y, text, 10.5, "helv", 8)
    doc.set_metadata({"title": PAGES[0][0][1], "author": "SocraticRAG fixtures"})
    doc.save(out, garbage=3, deflate=True)
    return out


if __name__ == "__main__":
    print("wrote", build())
