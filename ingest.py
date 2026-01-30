import argparse
import os
from typing import List, Tuple, Dict, Any, Iterable

from tqdm import tqdm

from pinecone_store import PineconeRAGStore, DEFAULT_DIMENSION
from pdf_utils import iter_pdf_chunks
from dotenv import load_dotenv

load_dotenv()


def batched(iterable: Iterable, batch_size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a medical PDF into Pinecone (embeddings via Pinecone Inference)."
    )
    parser.add_argument("--pdf", default="data/Medical_book.pdf", help="Path to the PDF to ingest.")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--dimension",
        type=int,
        default=DEFAULT_DIMENSION,
        help="Vector dimension (default fits multilingual-e5-large).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        raise FileNotFoundError(f"PDF not found: {args.pdf}")

    store = PineconeRAGStore()
    store.ensure_index(dimension=args.dimension)

    total = 0
    chunk_iter = iter_pdf_chunks(args.pdf, chunk_size=args.chunk_size, overlap=args.overlap)

    for batch in tqdm(batched(chunk_iter, args.batch_size), desc="Embedding+Upserting", unit="batch"):
        texts = [b.text for b in batch]
        vectors = store.embed(texts, input_type="passage")

        items: List[Tuple[str, List[float], Dict[str, Any]]] = []
        for b, v in zip(batch, vectors):
            vec_id = f"p{b.page:04d}-c{b.chunk_id:04d}"
            md = {
                "source": os.path.basename(args.pdf),
                "page": b.page,
                "chunk": b.chunk_id,
                "text": b.text,
            }
            items.append((vec_id, v, md))

        store.upsert(items)
        total += len(items)

    print(f"✅ Done. Upserted {total} chunks into index '{store.index_name}' (namespace '{store.namespace}').")


if __name__ == "__main__":
    main()
