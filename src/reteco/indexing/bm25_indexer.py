"""Lexical BM25 corpus indexer using Pyserini Lucene analyzer and Gensim."""

from __future__ import annotations

import json
import os
import pickle
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.data_loader import load_corpus
from reteco.models import Document, IndexStats

AnalyzeFn = Callable[[str], list[str]]


def ensure_java_env() -> None:
    """Auto-configure `JAVA_HOME` and `JVM_PATH` if unset on Windows/Linux/macOS."""
    java_home = os.environ.get("JAVA_HOME", "").strip()
    jvm_path = os.environ.get("JVM_PATH", "").strip()
    if java_home and Path(java_home).is_dir() and jvm_path and Path(jvm_path).is_file():
        return

    system = platform.system()
    jvm_rel = (
        Path("bin/server/jvm.dll")
        if system == "Windows"
        else Path("lib/server/libjvm.dylib")
        if system == "Darwin"
        else Path("lib/server/libjvm.so")
    )

    candidates: list[Path] = []
    if java_home:
        candidates.append(Path(java_home))

    java_exe = shutil.which("java")
    if java_exe:
        exe_path = Path(java_exe).resolve()
        # Exclude Windows javapath shims; real JDKs sit under bin/java.exe
        if exe_path.parent.name.lower() == "bin":
            candidates.append(exe_path.parent.parent)

    if system == "Windows":
        for root in (
            Path("C:/Program Files/Java"),
            Path("C:/Program Files/Eclipse Adoptium"),
            Path("C:/Program Files/Microsoft"),
            Path("C:/Program Files/Amazon Corretto"),
        ):
            if root.is_dir():
                candidates.extend(sorted(root.glob("jdk*"), reverse=True))
    elif system == "Darwin":
        vm_root = Path("/Library/Java/JavaVirtualMachines")
        if vm_root.is_dir():
            candidates.extend(
                sorted((p / "Contents/Home" for p in vm_root.iterdir()), reverse=True)
            )
    else:
        jvm_root = Path("/usr/lib/jvm")
        if jvm_root.is_dir():
            candidates.extend(sorted(jvm_root.iterdir(), reverse=True))

    for home in candidates:
        candidate_jvm = home / jvm_rel
        if home.is_dir() and candidate_jvm.is_file():
            os.environ["JAVA_HOME"] = str(home)
            os.environ["JVM_PATH"] = str(candidate_jvm)
            return

    raise RuntimeError(
        "Unable to locate a valid JDK for Pyserini (`JAVA_HOME` / `JVM_PATH`). "
        "Install JDK 21+ and set `JAVA_HOME` and `JVM_PATH`."
    )


def create_lucene_analyzer_fn(
    stemming: bool = True,
    stopwords: bool = True,
) -> AnalyzeFn:
    """Create a Lucene English analyzer callable via `pyserini.analysis`."""
    ensure_java_env()
    try:
        from pyserini import analysis  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pyserini is required for Lucene BM25 indexing and retrieval. "
            "Install dependencies with `uv sync`."
        ) from exc

    lucene_analyzer = analysis.Analyzer(
        analysis.get_lucene_analyzer(
            language="en",
            stemming=stemming,
            stopwords=stopwords,
        )
    )
    return lucene_analyzer.analyze


def bm25_index_is_cached(index_dir: Path) -> bool:
    """Return True if all required BM25 index artifacts already exist."""
    required = (
        "doc_ids.json",
        "dictionary.gensim",
        "similarity.gensim",
        "index_stats.json",
    )
    return all((index_dir / name).is_file() for name in required)


def _dir_size_bytes(path: Path) -> int:
    """Compute total disk footprint of BM25 index files in `path`."""
    total = 0
    for fp in path.iterdir():
        if fp.is_file() and not fp.name.endswith(".tmp"):
            total += fp.stat().st_size
    return total


_GENERIC_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "about", "after", "all", "also", "any", "because", "been", "before",
        "being", "between", "both", "can", "could", "did", "does", "doing",
        "done", "down", "during", "each", "even", "few", "first", "from",
        "get", "had", "has", "have", "having", "her", "here", "him", "his",
        "how", "into", "its", "just", "like", "make", "many", "may", "might",
        "more", "most", "much", "must", "need", "new", "now", "off", "one",
        "only", "other", "our", "out", "over", "own", "same", "see", "she",
        "should", "some", "still", "take", "than", "that", "them", "then",
        "there", "these", "they", "this", "those", "through", "time", "too",
        "two", "under", "use", "used", "using", "very", "want", "way", "well",
        "were", "what", "when", "where", "which", "while", "who", "why", "will",
        "with", "work", "would", "you", "your",
    }
)


def _extract_sample_terms(dictionary: Any, doc_count: int, limit: int = 15) -> list[str]:
    """Select representative domain-informative unigrams from a Gensim Dictionary."""
    max_df = max(2, int(0.15 * doc_count))
    candidates: list[tuple[int, str]] = []
    for token_id, df in dictionary.dfs.items():
        term = dictionary[token_id]
        if len(term) < 3 or not term.isalpha() or term in _GENERIC_FUNCTION_WORDS:
            continue
        if df < 2 or df > max_df:
            continue
        candidates.append((int(df), term))

    if not candidates:
        candidates = [
            (int(df), dictionary[tid])
            for tid, df in dictionary.dfs.items()
            if len(dictionary[tid]) >= 2 and dictionary[tid] not in _GENERIC_FUNCTION_WORDS
        ]

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [term for _, term in candidates[:limit]]


def _build_similarity(
    bows: list[list[tuple[int, int]]],
    dictionary: Any,
    k1: float,
    b: float,
) -> Any:
    """Build Gensim `SparseMatrixSimilarity` using `LuceneBM25Model(k1, b)`."""
    from gensim.models import LuceneBM25Model
    from gensim.similarities import SparseMatrixSimilarity

    model = LuceneBM25Model(dictionary=dictionary, k1=k1, b=b)
    bm25_corpus = model[bows]
    return SparseMatrixSimilarity(
        bm25_corpus,
        num_docs=len(bows),
        num_terms=len(dictionary),
        normalize_queries=False,
        normalize_documents=False,
    )


class BM25Indexer:
    """Builds per-domain Lucene-analyzed Gensim BM25 indexes and exports term stats."""

    def __init__(
        self,
        settings: Settings | None = None,
        analyzer_fn: AnalyzeFn | None = None,
        raw_analyzer_fn: AnalyzeFn | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._analyzer_fn = analyzer_fn
        self._raw_analyzer_fn = raw_analyzer_fn

    def _get_analyzer_fn(self) -> AnalyzeFn:
        if self._analyzer_fn is None:
            self._analyzer_fn = create_lucene_analyzer_fn(
                stemming=True, stopwords=True
            )
        return self._analyzer_fn

    def _get_raw_analyzer_fn(self) -> AnalyzeFn:
        if self._raw_analyzer_fn is None:
            self._raw_analyzer_fn = create_lucene_analyzer_fn(
                stemming=False, stopwords=False
            )
        return self._raw_analyzer_fn

    def build_index(
        self,
        documents: list[Document],
        index_dir: Path,
        domain: str,
        force: bool = False,
        compute_term_stats: bool = True,
    ) -> IndexStats:
        """Analyze documents with Lucene English Analyzer and build a cached BM25 index."""
        from gensim.corpora import Dictionary
        from gensim.similarities import SparseMatrixSimilarity

        k1 = self.settings.bm25_k1
        b = self.settings.bm25_b
        stats_path = index_dir / "index_stats.json"
        bows_path = index_dir / "bows.pkl"
        dict_path = index_dir / "dictionary.gensim"
        sim_path = index_dir / "similarity.gensim"

        if not force and bm25_index_is_cached(index_dir):
            cached = IndexStats.model_validate_json(stats_path.read_text(encoding="utf-8"))
            cached_k1 = cached.extra.get("k1")
            cached_b = cached.extra.get("b")
            if cached_k1 == k1 and cached_b == b:
                return cached

            # Re-weight cached BoWs if only `(k1, b)` changed during hyperparameter tuning
            if bows_path.is_file() and dict_path.is_file():
                t0 = time.perf_counter()
                dictionary = Dictionary.load(str(dict_path))
                with bows_path.open("rb") as fh:
                    bows = pickle.load(fh)
                similarity = _build_similarity(bows, dictionary, k1=k1, b=b)
                tmp_sim = index_dir / "similarity.gensim.tmp"
                similarity.save(str(tmp_sim), separately=[])
                tmp_sim.replace(sim_path)

                cached.index_time_sec = round(time.perf_counter() - t0, 3)
                cached.index_size_bytes = _dir_size_bytes(index_dir)
                cached.extra["k1"] = k1
                cached.extra["b"] = b
                tmp_stats = stats_path.with_suffix(".json.tmp")
                tmp_stats.write_text(cached.model_dump_json(indent=2), encoding="utf-8")
                tmp_stats.replace(stats_path)
                return cached

        if not documents:
            raise ValueError(f"Cannot build BM25 index for '{domain}': empty corpus.")

        index_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        analyze = self._get_analyzer_fn()
        doc_ids = [doc.doc_id for doc in documents]
        tokenized_docs: list[list[str]] = [
            analyze(doc.content)
            for doc in tqdm(
                documents,
                desc=f"  bm25 analyze [{domain}]",
                unit="doc",
                leave=False,
            )
        ]

        dictionary = Dictionary(tokenized_docs)
        bows = [dictionary.doc2bow(toks) for toks in tokenized_docs]
        unique_terms_after = len(dictionary)

        unique_terms_before: int | None = None
        retention_pct: float | None = None
        if compute_term_stats:
            raw_analyze = self._get_raw_analyzer_fn()
            raw_vocab: set[str] = set()
            for doc in tqdm(
                documents,
                desc=f"  bm25 raw vocab [{domain}]",
                unit="doc",
                leave=False,
            ):
                raw_vocab.update(raw_analyze(doc.content))
            unique_terms_before = len(raw_vocab)
            retention_pct = (
                round(100.0 * unique_terms_after / unique_terms_before, 2)
                if unique_terms_before > 0
                else 0.0
            )
            del raw_vocab

        sample_terms = _extract_sample_terms(dictionary, len(documents), limit=15)
        del tokenized_docs

        similarity: SparseMatrixSimilarity = _build_similarity(
            bows, dictionary, k1=k1, b=b
        )

        # Persist artifacts atomically
        tmp_doc_ids = index_dir / "doc_ids.json.tmp"
        tmp_doc_ids.write_text(json.dumps(doc_ids), encoding="utf-8")
        tmp_doc_ids.replace(index_dir / "doc_ids.json")

        tmp_dict = index_dir / "dictionary.gensim.tmp"
        dictionary.save(str(tmp_dict), separately=[])
        tmp_dict.replace(dict_path)

        tmp_bows = index_dir / "bows.pkl.tmp"
        with tmp_bows.open("wb") as fh:
            pickle.dump(bows, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_bows.replace(bows_path)

        tmp_sim = index_dir / "similarity.gensim.tmp"
        similarity.save(str(tmp_sim), separately=[])
        tmp_sim.replace(sim_path)

        elapsed = round(time.perf_counter() - t0, 3)

        term_stats = {
            "domain": domain,
            "doc_count": len(doc_ids),
            "unique_terms_before": unique_terms_before,
            "unique_terms_after": unique_terms_after,
            "retention_pct": retention_pct,
            "sample_terms": sample_terms,
            "k1": k1,
            "b": b,
            "index_time_sec": elapsed,
            "index_size_bytes": _dir_size_bytes(index_dir),
        }
        tmp_term = index_dir / "term_stats.json.tmp"
        tmp_term.write_text(json.dumps(term_stats, indent=2), encoding="utf-8")
        tmp_term.replace(index_dir / "term_stats.json")

        stats = IndexStats(
            domain=domain,
            index_type="lucene_bm25_gensim",
            model_name="lucene-english-bm25",
            doc_count=len(doc_ids),
            dim=unique_terms_after,
            index_time_sec=elapsed,
            index_size_bytes=_dir_size_bytes(index_dir),
            extra={
                "k1": k1,
                "b": b,
                "analyzer": "lucene_english_porter_stopwords",
                "unique_terms_before": unique_terms_before,
                "unique_terms_after": unique_terms_after,
                "retention_pct": retention_pct,
                "sample_terms": sample_terms,
            },
        )
        tmp_stats = stats_path.with_suffix(".json.tmp")
        tmp_stats.write_text(stats.model_dump_json(indent=2), encoding="utf-8")
        tmp_stats.replace(stats_path)
        return stats


def build_bm25_index(
    domain: str,
    corpus_path: Path,
    index_dir: Path,
    force: bool = False,
    settings: Settings | None = None,
    doc_key: str = "doc_id",
    compute_term_stats: bool = True,
) -> IndexStats:
    """Load corpus from `corpus_path` and build (or load cached) BM25 index."""
    cfg = settings or get_settings()
    if not force and bm25_index_is_cached(index_dir):
        stats_path = index_dir / "index_stats.json"
        cached = IndexStats.model_validate_json(stats_path.read_text(encoding="utf-8"))
        if (
            cached.extra.get("k1") == cfg.bm25_k1
            and cached.extra.get("b") == cfg.bm25_b
        ):
            return cached

    documents = load_corpus(corpus_path, doc_key=doc_key)
    indexer = BM25Indexer(settings=cfg)
    return indexer.build_index(
        documents=documents,
        index_dir=index_dir,
        domain=domain,
        force=force,
        compute_term_stats=compute_term_stats,
    )
