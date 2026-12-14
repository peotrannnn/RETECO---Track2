"""Unit tests for Member 2 pipeline (Dense, Weighted RRF, Cross-Encoder, Cranfield, CLI)."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reteco.config import DOMAINS, Settings
from reteco.data_loader import (
    load_cranfield_corpus,
    load_cranfield_qrels,
    load_cranfield_queries,
    load_turns,
    resolve_domains,
    restrict_qrels_to_corpus,
)
from reteco.evaluation.cranfield import (
    calculate_cranfield_metrics,
    run_cranfield_dense,
    run_cranfield_fuse,
    run_cranfield_rerank,
)
from reteco.evaluation.eval_runner import (
    aggregate_run_summary,
    evaluate_domain_run,
    validate_trec_file,
)
from reteco.evaluation.trec_io import read_trec_run, trec_to_score_dict, write_trec_run
from reteco.indexing.dense_indexer import DenseIndexer, _iter_token_bounded_batches
from reteco.main import _default_fuse_run_id, build_parser
from reteco.models import Document, ProcessedQuery, ScoredDoc
from reteco.query_processing.base import load_or_build_queries
from reteco.query_processing.simple import ConcatHistoryProcessor, RawQueryProcessor
from reteco.ranking.fusion import fuse_runs, fuse_trec_files
from reteco.ranking.reranker import CrossEncoderReranker
from reteco.retrieval.dense import DenseRetriever


class _FakeIndexFlatIP:
    """Minimal pure-NumPy drop-in for `faiss.IndexFlatIP` when faiss-cpu is absent."""

    def __init__(self, dim: int) -> None:
        self.d = dim
        self._vecs = np.zeros((0, dim), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vecs.shape[0])

    def add(self, mat: np.ndarray) -> None:
        arr = np.asarray(mat, dtype=np.float32)
        self._vecs = arr if self.ntotal == 0 else np.vstack([self._vecs, arr])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = np.asarray(queries, dtype=np.float32) @ self._vecs.T
        order = np.argsort(-sims, axis=1)[:, :k]
        top_scores = np.take_along_axis(sims, order, axis=1)
        return top_scores.astype(np.float32), order.astype(np.int64)


def _make_fake_faiss_module() -> types.ModuleType:
    mod = types.ModuleType("faiss")

    def normalize_l2(arr: np.ndarray) -> None:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms

    def write_index(index: _FakeIndexFlatIP, path: str) -> None:
        with open(path, "wb") as fh:
            np.save(fh, index._vecs)

    def read_index(path: str) -> _FakeIndexFlatIP:
        with open(path, "rb") as fh:
            vecs = np.load(fh)
        idx = _FakeIndexFlatIP(vecs.shape[1])
        idx.add(vecs)
        return idx

    mod.IndexFlatIP = _FakeIndexFlatIP  # type: ignore[attr-defined]
    mod.normalize_L2 = normalize_l2  # type: ignore[attr-defined]
    mod.write_index = write_index  # type: ignore[attr-defined]
    mod.read_index = read_index  # type: ignore[attr-defined]
    return mod


def _deterministic_embed(texts: list[str], input_type: str) -> list[list[float]]:
    """Deterministic 8-D toy embedding with keyword axes + text-hash tie-breakers."""
    out: list[list[float]] = []
    for text in texts:
        t = text.lower()
        h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(t[:120]))
        vec = [
            1.0 if ("drone" in t or "motor" in t) else 0.1,
            1.0 if ("law" in t or "statute" in t) else 0.1,
            1.0 if ("economics" in t or "inflation" in t) else 0.1,
            0.5 if input_type == "query" else 0.4,
            ((h % 97) + 1) / 1000.0,
            (((h // 7) % 89) + 1) / 1000.0,
            (((h // 13) % 83) + 1) / 1000.0,
            (((h // 19) % 79) + 1) / 1000.0,
        ]
        out.append(vec)
    return out


class TestMember2Pipeline(unittest.TestCase):
    def test_resolve_domains_and_cli_parser(self) -> None:
        self.assertEqual(len(DOMAINS), 11)
        self.assertEqual(resolve_domains("all"), list(DOMAINS))
        self.assertEqual(resolve_domains("drones,law,economics"), ["drones", "law", "economics"])
        with self.assertRaises(ValueError):
            resolve_domains("nonexistent_domain")

        self.assertEqual(
            _default_fuse_run_id("dev_bm25_qr", "dev_dense_qr", 0.7, 60),
            "dev_fuse_bm25_qr_dense_qr_a0.7_k60",
        )
        parser = build_parser()
        args = parser.parse_args(
            ["fuse", "--run-a", "dev_bm25_qr", "--run-b", "dev_dense_qr", "--alpha", "0.7", "--k-rrf", "60"]
        )
        self.assertEqual(args.command, "fuse")
        self.assertAlmostEqual(args.alpha, 0.7)

    def test_query_processors_and_data_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dom_dir = root / "reteco_data" / "track2_recor" / "drones"
            dom_dir.mkdir(parents=True)
            (dom_dir / "benchmark_train.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "ex_1",
                            "turns": [
                                {
                                    "turn_id": 1,
                                    "query": "What is ESC?",
                                    "conversation_history": "No previous conversation.",
                                    "gold_doc_ids": ["d1"],
                                },
                                {
                                    "turn_id": 2,
                                    "query": "Why does it overheat?",
                                    "conversation_history": "User: What is ESC?\nAssistant: Electronic speed controller.",
                                    "gold_doc_ids": ["d2"],
                                },
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            settings = Settings(
                project_root=root,
                reteco_data_dir=root / "reteco_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            turns = load_turns("drones", "train", settings=settings)
            self.assertEqual([t.qid for t in turns], ["ex_1_turn_1", "ex_1_turn_2"])
            self.assertEqual(turns[0].conversation_history, "")

            raw_q = load_or_build_queries(
                "drones", "train", "raw", turns, processor=RawQueryProcessor(), settings=settings
            )
            concat_q = load_or_build_queries(
                "drones", "train", "concat", turns, processor=ConcatHistoryProcessor(), settings=settings
            )
            self.assertEqual(raw_q[1].text, "Why does it overheat?")
            self.assertEqual(concat_q[0].text, "What is ESC?")
            self.assertIn("Conversation History:", concat_q[1].text)

            # Restrict qrels to corpus
            restricted = restrict_qrels_to_corpus(
                {"ex_1_turn_1": {"d1": 1, "missing_doc": 1}}, {"d1"}
            )
            self.assertEqual(restricted, {"ex_1_turn_1": {"d1": 1}})

    def test_trec_io_and_weighted_rrf_fusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a_path = root / "a.trec"
            run_b_path = root / "b.trec"
            out_path = root / "fused.trec"

            # Fail-fast when missing
            with self.assertRaises(FileNotFoundError):
                fuse_trec_files(run_a_path, run_b_path, out_path, run_id="fused")

            write_trec_run(
                run_a_path,
                {"q1": [("d1", 10.0), ("d2", 5.0)]},
                run_id="run_a",
            )
            write_trec_run(
                run_b_path,
                {"q1": [("d2", 0.9), ("d3", 0.8)]},
                run_id="run_b",
            )
            fuse_trec_files(
                run_a_path,
                run_b_path,
                out_path,
                run_id="fused",
                alpha=0.7,
                k_rrf=60,
            )
            fused = read_trec_run(out_path)["q1"]
            scores = {d.doc_id: d.score for d in fused}
            self.assertAlmostEqual(scores["d1"], 0.7 / 61, places=8)
            self.assertAlmostEqual(scores["d2"], 0.7 / 62 + 0.3 / 61, places=8)
            self.assertAlmostEqual(scores["d3"], 0.3 / 62, places=8)
            self.assertEqual([d.doc_id for d in fused], ["d2", "d1", "d3"])
            validate_trec_file(out_path)

    def test_cross_encoder_reranker_ordering_and_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "documents.jsonl"
            corpus_path.write_text(
                "\n".join(
                    [
                        json.dumps({"doc_id": "d1", "content": "low relevance text"}),
                        json.dumps({"doc_id": "d2", "content": "exact answer text"}),
                        json.dumps({"doc_id": "d3", "content": "tail doc text"}),
                    ]
                ),
                encoding="utf-8",
            )
            in_run = root / "in.trec"
            out_run = root / "out.trec"
            write_trec_run(
                in_run,
                {"q1": [("d1", 0.9), ("d2", 0.5), ("d3", 0.1)]},
                run_id="base",
            )

            def fake_score(pairs: list[tuple[str, str]]) -> list[float]:
                return [5.0 if "exact answer" in doc else -1.0 for _, doc in pairs]

            reranker = CrossEncoderReranker(score_fn=fake_score, batch_size=2)
            reranker.rerank_trec_file(
                in_run_path=in_run,
                out_run_path=out_run,
                queries_by_qid={"q1": "find exact answer"},
                corpus_path=corpus_path,
                run_id="rerank2",
                top_k=2,
                keep_tail=True,
            )
            rows = read_trec_run(out_run)["q1"]
            self.assertEqual([r.doc_id for r in rows], ["d2", "d1", "d3"])
            self.assertGreater(rows[0].score, rows[1].score)
            self.assertGreater(rows[1].score, rows[2].score)
            validate_trec_file(out_run, corpus_path=corpus_path, doc_key="doc_id")

    def test_dense_indexer_checkpoint_resume_and_retriever(self) -> None:
        fake_faiss = _make_fake_faiss_module()
        with patch.dict(sys.modules, {"faiss": fake_faiss}):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = Settings(
                    project_root=root,
                    artifacts_dir=root / "artifacts",
                    runs_dir=root / "runs",
                    logs_dir=root / "logs",
                    dense_batch_size=2,
                    dense_dim=8,
                )
                docs = [
                    Document(doc_id="d_drone", content="FPV drone motor lubrication"),
                    Document(doc_id="d_law", content="Contract statute interpretation"),
                    Document(doc_id="d_econ", content="Monetary inflation dynamics"),
                    Document(doc_id="d_empty", content="   "),
                ]
                batches = _iter_token_bounded_batches([d.content for d in docs], 2, 1000)
                self.assertEqual(batches, [(0, 2), (2, 4)])

                index_dir = root / "artifacts" / "indexes" / "drones" / "dense_test"
                indexer = DenseIndexer(settings=settings, embed_fn=_deterministic_embed)
                stats = indexer.build_index(docs, index_dir=index_dir, domain="drones")
                self.assertEqual(stats.doc_count, 4)
                self.assertEqual(stats.dim, 8)
                self.assertTrue((index_dir / "faiss.index").is_file())
                self.assertTrue((index_dir / "doc_ids.json").is_file())

                q_cache = root / "artifacts" / "q_cache.npy"
                retriever = DenseRetriever(
                    index_dir=index_dir,
                    run_id="test_dense",
                    settings=settings,
                    embed_fn=_deterministic_embed,
                    query_embed_cache_path=q_cache,
                )
                queries = [
                    ProcessedQuery(
                        qid="q1",
                        domain="drones",
                        split="dev",
                        query_mode="raw",
                        text="drone motor question",
                    ),
                    ProcessedQuery(
                        qid="q2",
                        domain="drones",
                        split="dev",
                        query_mode="raw",
                        text="inflation policy",
                    ),
                ]
                res = retriever.retrieve(queries, top_k=3)
                self.assertEqual(res["q1"][0].doc_id, "d_drone")
                self.assertEqual(res["q2"][0].doc_id, "d_econ")
                self.assertTrue(q_cache.is_file())
                retriever.close()

    def test_end_to_end_reteco_eval_and_cranfield_isolation(self) -> None:
        fake_faiss = _make_fake_faiss_module()
        with patch.dict(sys.modules, {"faiss": fake_faiss}):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                real_cranfield = Path(__file__).resolve().parent.parent / "cranfield_data"
                settings = Settings(
                    project_root=Path(__file__).resolve().parent.parent,
                    reteco_data_dir=root / "reteco_data",
                    cranfield_data_dir=real_cranfield,
                    artifacts_dir=root / "artifacts",
                    runs_dir=root / "runs",
                    logs_dir=root / "logs",
                    dense_batch_size=128,
                    dense_query_batch_size=128,
                )

                # Verify real Cranfield dataset loads and isolated Dense->Fuse->Rerank->Eval works
                if (real_cranfield / "documents.jsonl").is_file():
                    self.assertEqual(len(load_cranfield_corpus(settings)), 1400)
                    self.assertEqual(len(load_cranfield_queries(settings)), 225)
                    self.assertGreater(len(load_cranfield_qrels(settings)), 200)

                    m_dense = run_cranfield_dense(
                        run_id="cran_dense_test",
                        top_k=None,
                        score_threshold=0.5,
                        settings=settings,
                        embed_fn=_deterministic_embed,
                    )
                    self.assertEqual(m_dense["evaluation_scope"], "full_dataset_no_k")
                    for key in ("MAP", "P", "R", "F1", "Rprec"):
                        self.assertIn(key, m_dense)

                    m_fuse = run_cranfield_fuse(
                        run_a="cran_dense_test",
                        run_b="cran_dense_test",
                        run_id="cran_fuse_test",
                        alpha=0.6,
                        k_rrf=60,
                        top_k=None,
                        settings=settings,
                    )
                    self.assertAlmostEqual(m_fuse["MAP"], m_dense["MAP"], places=4)
                    self.assertIn("best_threshold_sweep", m_fuse)

                    m_rerank = run_cranfield_rerank(
                        source_run_id="cran_fuse_test",
                        run_id="cran_rerank_test",
                        top_k=5,
                        positive_only=True,
                        settings=settings,
                        score_fn=lambda pairs: [float(len(d)) for _, d in pairs],
                    )
                    self.assertIn("F1", m_rerank)
                    self.assertEqual(m_rerank["evaluation_scope"], "full_dataset_no_k")
                    self.assertFalse((root / "runs" / "summary.json").exists())

                # Verify RETECO domain evaluation wrapper (format_checker + scorer + pytrec_eval)
                dom_dir = settings.track2_domain_dir("drones")
                dom_dir.mkdir(parents=True)
                (dom_dir / "documents.jsonl").write_text(
                    "\n".join(
                        [
                            json.dumps({"doc_id": "d1", "content": "doc 1"}),
                            json.dumps({"doc_id": "d2", "content": "doc 2"}),
                        ]
                    ),
                    encoding="utf-8",
                )
                (dom_dir / "qrels_dev.txt").write_text(
                    "ex_1_turn_1\t0\td1\t1\nex_1_turn_2\t0\td2\t1\n",
                    encoding="utf-8",
                )
                run_path = settings.domain_run_dir("dev_dense_raw", "drones") / "run.trec"
                write_trec_run(
                    run_path,
                    {
                        "ex_1_turn_1": [("d1", 0.9), ("d2", 0.1)],
                        "ex_1_turn_2": [("d2", 0.8), ("d1", 0.2)],
                    },
                    run_id="dev_dense_raw",
                )
                dom_metrics = evaluate_domain_run(
                    run_id="dev_dense_raw", domain="drones", split="dev", settings=settings
                )
                self.assertEqual(dom_metrics["NDCG@10"], 1.0)
                self.assertEqual(dom_metrics["by_turn"], {"T1": 1.0, "T2": 1.0})

                summary = aggregate_run_summary(
                    run_id="dev_dense_raw",
                    domains=["drones"],
                    split="dev",
                    settings=settings,
                )
                self.assertEqual(summary["macro_average"]["NDCG@10"], 1.0)
                self.assertTrue(settings.experiments_log_path().is_file())

    def test_dense_query_cache_invalidates_on_text_change(self) -> None:
        from reteco.indexing.dense_indexer import DenseIndexer
        from reteco.models import Document, ProcessedQuery
        from reteco.retrieval.dense import DenseRetriever

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(project_root=root, artifacts_dir=root / "artifacts")
            idx_dir = settings.index_dir("drones", "dense")
            docs = [Document(doc_id="d1", content="alpha"), Document(doc_id="d2", content="beta")]
            DenseIndexer(settings=settings, embed_fn=_deterministic_embed).build_index(
                documents=docs, index_dir=idx_dir, domain="drones"
            )

            call_count = 0

            def counting_embed(texts: list[str], input_type: str) -> list[list[float]]:
                nonlocal call_count
                call_count += 1
                return _deterministic_embed(texts, input_type)

            cache_path = root / "artifacts" / "queries" / "drones" / "dev_qr_test.npy"
            retriever = DenseRetriever(
                index_dir=idx_dir,
                settings=settings,
                embed_fn=counting_embed,
                query_embed_cache_path=cache_path,
            )
            q_v1 = [ProcessedQuery(qid="q1", domain="drones", split="dev", query_mode="qr", text="alpha")]
            q_v2 = [ProcessedQuery(qid="q1", domain="drones", split="dev", query_mode="qr", text="beta")]

            retriever.retrieve(q_v1, top_k=2)
            self.assertEqual(call_count, 1)
            # Same text hits cache
            retriever.retrieve(q_v1, top_k=2)
            self.assertEqual(call_count, 1)
            # Changed query text invalidates cache despite identical qid
            retriever.retrieve(q_v2, top_k=2)
            self.assertEqual(call_count, 2)
            retriever.close()

    def test_prefer_richer_mode_for_fuse_and_rerank(self) -> None:
        from reteco.main import _prefer_richer_mode

        self.assertEqual(_prefer_richer_mode("concat", "qr"), "qr")
        self.assertEqual(_prefer_richer_mode("qr", "concat"), "qr")
        self.assertEqual(_prefer_richer_mode("raw", "concat"), "concat")
        self.assertEqual(_prefer_richer_mode("raw", "raw"), "raw")


if __name__ == "__main__":
    unittest.main()
