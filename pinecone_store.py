import os
import time
from typing import Any, Dict, List, Tuple

import requests
from dotenv import load_dotenv
load_dotenv()


# We prefer the official Pinecone SDK, but we keep a REST fallback for embeddings.
try:
    from pinecone import Pinecone, ServerlessSpec  # type: ignore
except Exception as e:  # pragma: no cover
    Pinecone = None  # type: ignore
    ServerlessSpec = None  # type: ignore


DEFAULT_EMBED_MODEL = os.getenv("PINECONE_EMBED_MODEL", "multilingual-e5-large")
DEFAULT_DIMENSION = int(os.getenv("PINECONE_DIMENSION", "1024"))  # multilingual-e5-large is 1024-dim in Pinecone docs
DEFAULT_METRIC = os.getenv("PINECONE_METRIC", "cosine")
DEFAULT_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
DEFAULT_REGION = os.getenv("PINECONE_REGION", "us-east-1")
DEFAULT_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "medical-book")


class PineconeRAGStore:
    def __init__(self) -> None:
        self.api_key = os.environ["PINECONE_API_KEY"]
        self.index_name = os.environ["PINECONE_INDEX_NAME"]
        self.namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
        self.embed_model = DEFAULT_EMBED_MODEL

        if Pinecone is None:
            raise RuntimeError(
                "pinecone package not installed. Add 'pinecone' to requirements.txt."
            )

        self.pc = Pinecone(api_key=self.api_key)
        self.index = self._get_index()

    def _list_index_names(self) -> List[str]:
        # list_indexes() returns different shapes across versions; normalize.
        out = self.pc.list_indexes()
        if hasattr(out, "names"):
            return list(out.names())
        if isinstance(out, dict) and "indexes" in out:
            return [i["name"] for i in out["indexes"]]
        if isinstance(out, list):
            return [i.get("name", str(i)) for i in out]
        return []

    def ensure_index(self, dimension: int = DEFAULT_DIMENSION) -> None:
        names = self._list_index_names()
        if self.index_name in names:
            return

        if ServerlessSpec is None:
            raise RuntimeError("ServerlessSpec not available from pinecone package.")

        # Create a serverless index (recommended for Render deployments).
        self.pc.create_index(
            name=self.index_name,
            dimension=dimension,
            metric=DEFAULT_METRIC,
            spec=ServerlessSpec(cloud=DEFAULT_CLOUD, region=DEFAULT_REGION),
        )

        # Wait until ready
        for _ in range(60):
            desc = self.pc.describe_index(self.index_name)
            ready = getattr(getattr(desc, "status", None), "ready", None)
            if ready is None and isinstance(desc, dict):
                ready = desc.get("status", {}).get("ready")
            if ready:
                return
            time.sleep(2)

        raise TimeoutError("Timed out waiting for Pinecone index to become ready.")

    def _get_index(self):
        # Prefer host-based index client as per SDK quickstart.
        desc = self.pc.describe_index(self.index_name)
        host = getattr(desc, "host", None)
        if host is None and isinstance(desc, dict):
            host = desc.get("host")
        if host:
            return self.pc.Index(host=host)

        # Fallback to name-based
        return self.pc.Index(self.index_name)

    # ---------- Embeddings ----------
    def embed(self, texts: List[str], input_type: str) -> List[List[float]]:
        # Preferred: SDK inference (pc.inference.embed)
        if hasattr(self.pc, "inference") and hasattr(self.pc.inference, "embed"):
            resp = self.pc.inference.embed(
                model=self.embed_model,
                inputs=texts,
                parameters={"input_type": input_type, "truncate": "END"},
            )
            data = getattr(resp, "data", None) or (resp.get("data") if isinstance(resp, dict) else None)
            if data is None:
                raise RuntimeError("Unexpected embedding response shape.")
            vectors: List[List[float]] = []
            for item in data:
                values = item.get("values") if isinstance(item, dict) else getattr(item, "values", None)
                if values is None:
                    raise RuntimeError("Missing 'values' in embedding item.")
                vectors.append(list(values))
            return vectors

        # Fallback: REST inference endpoint
        url = "https://api.pinecone.io/embed"
        headers = {
            "Api-Key": self.api_key,
            "Content-Type": "application/json",
            # Version header is required for newer inference APIs.
            "X-Pinecone-Api-Version": os.getenv("PINECONE_API_VERSION", "2025-10"),
        }
        payload = {
            "model": self.embed_model,
            "parameters": {"input_type": input_type, "truncate": "END"},
            "inputs": [{"text": t} for t in texts],
        }
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        j = r.json()
        vectors = [d["values"] for d in j.get("data", [])]
        return vectors

    # ---------- Vector ops ----------
    def upsert(self, items: List[Tuple[str, List[float], Dict[str, Any]]]) -> None:
        self.index.upsert(vectors=items, namespace=self.namespace)

    def query(self, vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        res = self.index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
        )
        matches = getattr(res, "matches", None) or (res.get("matches") if isinstance(res, dict) else None) or []
        out: List[Dict[str, Any]] = []
        for m in matches:
            md = getattr(m, "metadata", None) or (m.get("metadata") if isinstance(m, dict) else {}) or {}
            score = getattr(m, "score", None) or (m.get("score") if isinstance(m, dict) else None)
            out.append({"metadata": md, "score": score})
        return out
