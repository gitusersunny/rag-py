"""app/sample_docs.py — A small corpus to demo the pipeline without an upload."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class SampleDoc:
    name: str
    content: str


SAMPLE_DOCS = [
    SampleDoc(
        name="RAG_Overview.md",
        content="""# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation, or RAG, is an architecture that combines a
retrieval system with a generative language model. Instead of relying solely
on the parameters of a large language model to store facts, a RAG pipeline
fetches relevant passages from an external knowledge base and conditions the
generator on those passages.

## Why RAG exists

Large language models are trained on a static snapshot of the web. They
hallucinate facts, cannot easily cite sources, and become stale as the world
changes. Fine-tuning a model on new data is expensive and rigid. RAG offers a
cheaper alternative: keep the model frozen, and update the knowledge base
instead. The retriever acts as a soft memory the model can query at inference
time.

## The four stages

A typical RAG pipeline has four stages. First, indexing: documents are split
into chunks and each chunk is embedded into a vector. Second, the user asks a
question and the question is embedded with the same encoder. Third, retrieval:
the system finds the k chunks whose vectors are most similar to the question
vector, usually by cosine similarity. Fourth, generation: the retrieved chunks
are inserted into the language model's prompt and the model produces an answer
that is grounded in, and cites, those chunks.

## Common pitfalls

The most common RAG failure is poor chunking: chunks that are too large dilute
relevance, chunks that are too small lose context, and chunks that cut sentences
mid-way confuse the retriever. Overlap between consecutive chunks helps preserve
context across boundaries. Another frequent pitfall is a mismatch between the
embedding model used at index time and at query time; both must be identical,
otherwise the vectors live in incompatible spaces.
""",
    ),
    SampleDoc(
        name="Vector_Embeddings.txt",
        content="""Vector Embeddings for Text

An embedding is a mapping from a piece of text to a vector of real numbers.
The defining property of a good embedding is that texts with similar meaning
map to nearby points in the vector space. Modern embeddings are produced by
transformer models such as text-embedding-3, BGE, or E5, which are trained
with contrastive objectives so that related sentence pairs end up close
together and unrelated pairs end up far apart.

Dimensionality matters. Production embeddings range from 384 dimensions for
small models up to 1536 or 3072 for large ones. Higher dimensions capture
finer semantic distinctions but cost more storage and more compute per query.
For a mini RAG pipeline, 256 dimensions is usually enough to demonstrate
retrieval behavior on a small corpus.

Cosine similarity is the standard similarity function for text embeddings.
Because embedding models normalize their outputs, cosine similarity reduces to
a dot product. A similarity score close to 1 means the texts are nearly
parallel in vector space; a score close to 0 means they are orthogonal and
share no topical signal.

When no neural embedding model is available, classical methods such as TF-IDF
combined with a hashing trick can produce fixed-dimensional vectors that work
surprisingly well on short factual documents. The hashing trick projects each
token onto a fixed index in the vector, with a random sign, which avoids the
need to maintain a vocabulary table. This is the approach used in this mini
RAG pipeline for the embedding stage.
""",
    ),
    SampleDoc(
        name="Chunking_Strategies.md",
        content="""# Chunking Strategies for RAG

Chunking is the process of splitting a long document into shorter passages
before embedding. The goal is to produce chunks that are small enough to be
topically focused, but large enough to carry a complete idea.

## Fixed-size chunking

The simplest strategy is fixed-size chunking: cut the text every N characters.
This is fast and predictable but can split sentences or even words in the
middle. Adding an overlap of 10 to 20 percent of the chunk size softens the
boundary problem, because the end of one chunk reappears at the start of the
next.

## Sentence-aware chunking

A better approach is sentence-aware chunking: split the text into sentences
first, then greedily pack sentences into a chunk until a target size is
reached. This guarantees that no sentence is cut in half, which makes both the
embedding and the final generation step happier. The mini pipeline in this
project uses sentence-aware chunking with a target size of 600 characters and
an overlap of 120 characters.

## Recursive and structural chunking

For structured documents like Markdown or HTML, recursive chunking respects
the document tree: it splits on headings first, then paragraphs, then
sentences, falling back to fixed-size only when a leaf section is still too
long. This preserves section context and tends to produce the cleanest
citations, because each chunk corresponds to a meaningful unit of the source.

## Choosing parameters

As a rule of thumb, chunk sizes between 400 and 800 characters work well for
factual Q&A. Smaller chunks improve retrieval precision but may starve the
generator of context; larger chunks give the generator more context but dilute
the similarity signal. Always measure retrieval recall on a held-out set of
questions before shipping.
""",
    ),
    SampleDoc(
        name="Citations_and_Trust.txt",
        content="""Citations and Trust in Generated Answers

The most important property of a RAG answer, beyond being correct, is being
verifiable. A reader should be able to check that each claim in the answer
comes from a real passage in the knowledge base. This is what citations
provide.

Inline numeric citations like [1] or [2,3] are the most compact format. Each
number refers to a numbered source passage that is displayed alongside the
answer. Hovering or clicking a citation should highlight the corresponding
source and, ideally, scroll to the exact span of text that was used.

Citation discipline must be enforced at the prompt level. The system prompt
should instruct the model to cite every claim and to refuse to invent citation
numbers. Even with a strong prompt, models occasionally hallucinate citations,
so a robust pipeline post-processes the answer to extract the cited numbers and
verify that every number maps to a real source. Numbers that do not map to any
source are dropped silently or flagged.

Beyond citations, a trustworthy answer should also surface the similarity
score of each retrieved source. A high score means the retriever is confident
the passage is relevant; a low score, especially below 0.2 for normalized
embeddings, is a strong signal that the retriever is guessing and the answer
may be unreliable. Showing the score lets the user calibrate their trust in
the answer.

Finally, the pipeline should be honest when it does not know. If the top
retrieved chunks all have very low similarity scores, the system should be
encouraged to say it could not find relevant evidence rather than inventing an
answer from the model's parametric memory.
""",
    ),
]
