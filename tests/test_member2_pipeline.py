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
from reteco.models import Document, IndexStats, ProcessedQuery, ScoredDoc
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

    def test_cli_falls_back_to_settings_and_tuned_defaults(self) -> None:
        from reteco.main import _cmd_cranfield, _cmd_fuse, _cmd_rerank, _cmd_retrieve

        default_settings = Settings()
        self.assertEqual(default_settings.bm25_k1, 0.9)
        self.assertEqual(default_settings.bm25_b, 0.4)
        self.assertEqual(default_settings.bm25_top_k, 1000)
        self.assertEqual(default_settings.dense_top_k, 1000)
        self.assertEqual(default_settings.rrf_alpha, 0.35)
        self.assertEqual(default_settings.rrf_k, 10)
        self.assertEqual(default_settings.rrf_top_k, 1000)
        self.assertEqual(default_settings.rerank_top_k, 100)
        self.assertEqual(default_settings.rerank_max_length, 1024)
        self.assertEqual(default_settings.qr_thinking_level, "MINIMAL")
        self.assertEqual(default_settings.qr_max_output_tokens, 2048)
        self.assertEqual(default_settings.qr_max_workers, 4)
        self.assertEqual(default_settings.qr_min_interval_sec, 3.2)

        parser = build_parser()
        ret_args = parser.parse_args(["retrieve", "--model", "bm25", "--query-mode", "raw"])
        self.assertIsNone(ret_args.top_k)
        fuse_args = parser.parse_args(["fuse", "--run-a", "a", "--run-b", "b"])
        self.assertIsNone(fuse_args.alpha)
        self.assertIsNone(fuse_args.k_rrf)
        self.assertIsNone(fuse_args.top_k)
        rerank_args = parser.parse_args(["rerank", "--run", "a"])
        self.assertIsNone(rerank_args.top_k)
        cran_args = parser.parse_args(["cranfield", "rerank", "--run", "a"])
        self.assertIsNone(cran_args.alpha)
        self.assertIsNone(cran_args.k_rrf)
        self.assertIsNone(cran_args.rerank_top_k)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom = Settings(
                project_root=root,
                reteco_data_dir=root / "reteco_data",
                cranfield_data_dir=root / "cranfield_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
                bm25_top_k=77,
                dense_top_k=88,
                rrf_alpha=0.4,
                rrf_k=15,
                rrf_top_k=99,
                rerank_top_k=25,
            )

            # retrieve (bm25 & dense) fallback to settings.bm25_top_k / dense_top_k
            captured_top_k: list[int] = []

            class _DummyBM25:
                def __init__(self, **_kwargs: object) -> None:
                    pass

                def retrieve(self, _queries: object, top_k: int = 0) -> dict[str, list[ScoredDoc]]:
                    captured_top_k.append(top_k)
                    return {}

                def close(self) -> None:
                    pass

            class _DummyDense(_DummyBM25):
                pass

            with (
                patch("reteco.main.load_turns", return_value=[]),
                patch("reteco.main.load_or_build_queries", return_value=[]),
                patch("reteco.main.load_corpus", return_value=[]),
                patch("reteco.main.DenseIndexer.build_index", return_value=IndexStats(
                    domain="drones", index_type="faiss.IndexFlatIP", model_name="voyage-4-large",
                    doc_count=0, dim=1024, index_time_sec=0.0, index_size_bytes=0
                )),
                patch("reteco.main.DenseRetriever", _DummyDense),
                patch("reteco.indexing.bm25_indexer.build_bm25_index", return_value=IndexStats(
                    domain="drones", index_type="lucene_bm25_gensim", model_name="bm25",
                    doc_count=0, dim=0, index_time_sec=0.0, index_size_bytes=0
                )),
                patch("reteco.retrieval.bm25.BM25Retriever", _DummyBM25),
                patch("reteco.main.write_trec_run") as mock_write,
                patch("reteco.main.evaluate_domain_run", return_value={"NDCG@10": 0.0, "num_topics": 0}),
                patch("reteco.main.save_run_metadata"),
                patch("reteco.main.aggregate_run_summary", return_value={"domains": {}, "macro_average": {}}),
            ):
                _cmd_retrieve(
                    parser.parse_args(["retrieve", "--model", "bm25", "--query-mode", "raw", "--domain", "drones"]),
                    custom,
                )
                _cmd_retrieve(
                    parser.parse_args(["retrieve", "--model", "dense", "--query-mode", "raw", "--domain", "drones"]),
                    custom,
                )
                self.assertEqual(captured_top_k, [77, 88])
                self.assertEqual(mock_write.call_args_list[0].kwargs["top_k"], 77)
                self.assertEqual(mock_write.call_args_list[1].kwargs["top_k"], 88)

            # fuse & rerank fallback to settings.rrf_* and settings.rerank_top_k
            for rid in ("run_a", "run_b"):
                p = custom.domain_run_dir(rid, "drones") / "run.trec"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")

            with (
                patch("reteco.main.fuse_trec_files") as mock_fuse,
                patch("reteco.main.evaluate_domain_run", return_value={"NDCG@10": 0.0}),
                patch("reteco.main.save_run_metadata"),
                patch("reteco.main.aggregate_run_summary", return_value={"domains": {}, "macro_average": {}}),
            ):
                _cmd_fuse(
                    parser.parse_args(["fuse", "--run-a", "run_a", "--run-b", "run_b", "--domain", "drones"]),
                    custom,
                )
                self.assertEqual(mock_fuse.call_args.kwargs["alpha"], 0.4)
                self.assertEqual(mock_fuse.call_args.kwargs["k_rrf"], 15)
                self.assertEqual(mock_fuse.call_args.kwargs["top_k"], 99)

            with (
                patch("reteco.main.load_turns", return_value=[]),
                patch("reteco.main.load_or_build_queries", return_value=[]),
                patch("reteco.main.CrossEncoderReranker") as mock_ce,
                patch("reteco.main.evaluate_domain_run", return_value={"NDCG@10": 0.0}),
                patch("reteco.main.save_run_metadata"),
                patch("reteco.main.aggregate_run_summary", return_value={"domains": {}, "macro_average": {}}),
            ):
                _cmd_rerank(
                    parser.parse_args(["rerank", "--run", "run_a", "--domain", "drones"]),
                    custom,
                )
                self.assertEqual(mock_ce.return_value.rerank_trec_file.call_args.kwargs["top_k"], 25)

            with patch("reteco.main.run_cranfield_fuse", return_value={}) as mock_cf_fuse:
                _cmd_cranfield(
                    parser.parse_args(["cranfield", "fuse", "--run-a", "run_a", "--run-b", "run_b"]),
                    custom,
                )
                self.assertEqual(mock_cf_fuse.call_args.kwargs["alpha"], 0.4)
                self.assertEqual(mock_cf_fuse.call_args.kwargs["k_rrf"], 15)

            with patch("reteco.main.run_cranfield_rerank", return_value={}) as mock_cf_rerank:
                _cmd_cranfield(
                    parser.parse_args(["cranfield", "rerank", "--run", "run_a"]),
                    custom,
                )
                self.assertEqual(mock_cf_rerank.call_args.kwargs["top_k"], 25)

    def test_voyage_embed_passes_output_dimension_from_settings(self) -> None:
        from reteco.indexing.dense_indexer import create_voyage_embed_fn

        captured_calls: list[dict[str, object]] = []

        class _FakeResp:
            def __init__(self, n: int) -> None:
                self.embeddings = [[0.1, 0.2] for _ in range(n)]

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def embed(self, **kwargs: object) -> _FakeResp:
                captured_calls.append(kwargs)
                return _FakeResp(len(kwargs["texts"]))  # type: ignore[arg-type]

        fake_voyageai = types.SimpleNamespace(Client=_FakeClient, error=types.SimpleNamespace())
        with patch.dict(sys.modules, {"voyageai": fake_voyageai}):
            fn = create_voyage_embed_fn(
                model_name="voyage-4-large",
                api_key="test-key",
                output_dimension=512,
            )
            out = fn(["hello"], "document")
            self.assertEqual(len(out), 1)
            self.assertEqual(
                captured_calls[-1],
                {
                    "texts": ["hello"],
                    "model": "voyage-4-large",
                    "input_type": "document",
                    "truncation": True,
                    "output_dimension": 512,
                },
            )

            settings = Settings(voyage_api_key="test-key", dense_dim=2048)
            indexer = DenseIndexer(settings=settings)
            indexer._get_embed_fn()(["doc"], "document")
            self.assertEqual(captured_calls[-1]["output_dimension"], 2048)

            with tempfile.TemporaryDirectory() as tmp:
                idx_dir = Path(tmp) / "idx"
                idx_dir.mkdir()
                (idx_dir / "doc_ids.json").write_text(json.dumps(["d1"]), encoding="utf-8")
                (idx_dir / "faiss.index").write_bytes(b"fake")
                fake_faiss = types.SimpleNamespace(
                    read_index=lambda _p: types.SimpleNamespace(ntotal=1, d=2048)
                )
                with patch("reteco.retrieval.dense._require_faiss", return_value=fake_faiss):
                    retriever = DenseRetriever(index_dir=idx_dir, settings=settings)
                    retriever._get_embed_fn()(["q"], "query")
                    self.assertEqual(captured_calls[-1]["output_dimension"], 2048)
                    self.assertEqual(captured_calls[-1]["input_type"], "query")

    def test_reranker_dtype_resolution_for_t4_and_ampere(self) -> None:
        from reteco.ranking.reranker import resolve_torch_dtype

        fake_t4 = types.SimpleNamespace(
            float16="fp16",
            bfloat16="bf16",
            float32="fp32",
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda _idx: (7, 5),
                is_bf16_supported=lambda: False,
            ),
        )
        self.assertEqual(resolve_torch_dtype("auto", fake_t4), "fp16")
        self.assertEqual(resolve_torch_dtype("auto", fake_t4, device="cpu"), "fp32")

        fake_ampere = types.SimpleNamespace(
            float16="fp16",
            bfloat16="bf16",
            float32="fp32",
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda _idx: (8, 0),
                is_bf16_supported=lambda: True,
            ),
        )
        self.assertEqual(resolve_torch_dtype("auto", fake_ampere), "bf16")
        self.assertEqual(resolve_torch_dtype("float16", fake_ampere), "fp16")

    def test_remote_reranker_api_client_gzip_and_retry(self) -> None:
        import gzip as _gzip
        import io
        import urllib.error

        from reteco.ranking.reranker import create_remote_reranker_score_fn

        seen_requests: list[dict[str, object]] = []
        attempts = {"count": 0}

        class _FakeHTTPResponse:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_FakeHTTPResponse":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            attempts["count"] += 1
            raw = _gzip.decompress(req.data)  # type: ignore[attr-defined]
            payload = json.loads(raw.decode("utf-8"))
            seen_requests.append(
                {
                    "url": req.full_url,  # type: ignore[attr-defined]
                    "auth": req.get_header("Authorization"),  # type: ignore[attr-defined]
                    "payload": payload,
                    "timeout": timeout,
                }
            )
            if attempts["count"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 503, "Busy", hdrs={}, fp=io.BytesIO(b"retry")  # type: ignore[attr-defined,arg-type]
                )
            scores = [float(len(d)) for _q, d in payload["pairs"]]
            return _FakeHTTPResponse(json.dumps({"scores": scores}).encode("utf-8"))

        with (
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("time.sleep") as mock_sleep,
        ):
            score_fn, cleanup = create_remote_reranker_score_fn(
                api_url="https://example.trycloudflare.com",
                model_name="Qwen/Qwen3-Reranker-0.6B",
                api_key="secret-token",
                max_length=1024,
                batch_size=16,
                max_retries=2,
            )
            out = score_fn([("q1", "short"), ("q1", "much longer doc")])
            cleanup()

        self.assertEqual(out, [5.0, 15.0])
        self.assertEqual(attempts["count"], 2)
        mock_sleep.assert_called_once()
        self.assertEqual(seen_requests[-1]["url"], "https://example.trycloudflare.com/rerank")
        self.assertEqual(seen_requests[-1]["auth"], "Bearer secret-token")
        self.assertEqual(seen_requests[-1]["payload"]["model"], "Qwen/Qwen3-Reranker-0.6B")

    def test_reranker_uses_remote_api_when_configured_and_cli_forwards_flags(self) -> None:
        from reteco.main import _cmd_rerank

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "documents.jsonl"
            corpus_path.write_text(
                "\n".join(
                    [
                        json.dumps({"doc_id": "d1", "content": "alpha"}),
                        json.dumps({"doc_id": "d2", "content": "beta long text"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            in_run = root / "in.trec"
            out_run = root / "out.trec"
            write_trec_run(in_run, {"q1": [("d1", 1.0), ("d2", 0.5)]}, run_id="src")

            with patch(
                "reteco.ranking.reranker.create_remote_reranker_score_fn",
                return_value=(lambda pairs: [float(len(d)) for _, d in pairs], lambda: None),
            ) as mock_remote:
                reranker = CrossEncoderReranker(
                    api_url="https://demo.trycloudflare.com",
                    api_batch_size=256,
                )
                reranker.rerank_trec_file(
                    in_run_path=in_run,
                    out_run_path=out_run,
                    queries_by_qid={"q1": "query"},
                    corpus_path=corpus_path,
                    run_id="api_rerank",
                    top_k=2,
                )
                reranker.close()

            mock_remote.assert_called_once()
            rows = read_trec_run(out_run)["q1"]
            self.assertEqual([r.doc_id for r in rows], ["d2", "d1"])

            parser = build_parser()
            args = parser.parse_args(
                [
                    "rerank",
                    "--run",
                    "run_a",
                    "--domain",
                    "drones",
                    "--api-url",
                    "https://demo.trycloudflare.com",
                    "--batch-size",
                    "16",
                    "--max-length",
                    "512",
                    "--dtype",
                    "float16",
                ]
            )
            custom = Settings(
                project_root=root,
                reteco_data_dir=root / "reteco_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            p = custom.domain_run_dir("run_a", "drones") / "run.trec"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("", encoding="utf-8")

            with (
                patch("reteco.main.load_turns", return_value=[]),
                patch("reteco.main.load_or_build_queries", return_value=[]),
                patch("reteco.main.CrossEncoderReranker") as mock_ce,
                patch("reteco.main.evaluate_domain_run", return_value={"NDCG@10": 0.0}),
                patch("reteco.main.save_run_metadata"),
                patch("reteco.main.aggregate_run_summary", return_value={"domains": {}, "macro_average": {}}),
            ):
                _cmd_rerank(args, custom)
                kwargs = mock_ce.call_args.kwargs
                self.assertEqual(kwargs["api_url"], "https://demo.trycloudflare.com")
                self.assertEqual(kwargs["batch_size"], 16)
                self.assertEqual(kwargs["max_length"], 512)
                self.assertEqual(kwargs["dtype"], "float16")
                self.assertIsNone(kwargs["instruct"])

    def test_reranker_instruct_end_to_end_client_cli_and_server(self) -> None:
        import gzip as _gzip
        import importlib.util
        from fastapi.testclient import TestClient

        from reteco.main import _cmd_rerank
        from reteco.ranking.reranker import create_remote_reranker_score_fn

        # 1. Remote client sends `"instruct"` when provided and omits it when blank/None
        sent_payloads: list[dict[str, object]] = []

        class _FakeHTTPResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_FakeHTTPResp":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResp:
            payload = json.loads(_gzip.decompress(req.data).decode("utf-8"))  # type: ignore[attr-defined]
            sent_payloads.append(payload)
            return _FakeHTTPResp(
                json.dumps({"scores": [1.0] * len(payload["pairs"])}).encode("utf-8")
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            fn_with, _ = create_remote_reranker_score_fn(
                api_url="https://demo.trycloudflare.com",
                instruct="  Retrieve explanatory passages answering the query.  ",
            )
            fn_with([("q", "d")])
            fn_none, _ = create_remote_reranker_score_fn(
                api_url="https://demo.trycloudflare.com",
                instruct="   ",
            )
            fn_none([("q", "d")])

        self.assertEqual(
            sent_payloads[0]["instruct"],
            "Retrieve explanatory passages answering the query.",
        )
        self.assertNotIn("instruct", sent_payloads[1])

        # 2. CLI `--instruct` forwards to CrossEncoderReranker and records in RunConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom = Settings(
                project_root=root,
                reteco_data_dir=root / "reteco_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            src_run = custom.domain_run_dir("run_a", "drones") / "run.trec"
            src_run.parent.mkdir(parents=True, exist_ok=True)
            src_run.write_text("", encoding="utf-8")

            parser = build_parser()
            args = parser.parse_args(
                [
                    "rerank",
                    "--run",
                    "run_a",
                    "--domain",
                    "drones",
                    "--instruct",
                    "Prioritize authoritative evidence passages.",
                ]
            )
            with (
                patch("reteco.main.load_turns", return_value=[]),
                patch("reteco.main.load_or_build_queries", return_value=[]),
                patch("reteco.main.CrossEncoderReranker") as mock_ce,
                patch("reteco.main.evaluate_domain_run", return_value={"NDCG@10": 0.0}),
                patch("reteco.main.save_run_metadata") as mock_save_meta,
                patch(
                    "reteco.main.aggregate_run_summary",
                    return_value={"domains": {}, "macro_average": {}},
                ),
            ):
                _cmd_rerank(args, custom)
                self.assertEqual(
                    mock_ce.call_args.kwargs["instruct"],
                    "Prioritize authoritative evidence passages.",
                )
                saved_cfg = mock_save_meta.call_args.args[0]
                self.assertEqual(
                    saved_cfg.ranking_config["rerank_instruct"],
                    "Prioritize authoritative evidence passages.",
                )

        # 3. Kaggle HTTP server accepts `instruct` / `Instruct` and per-request `max_length`
        server_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_rerank_server.py"
        spec = importlib.util.spec_from_file_location("kaggle_rerank_server", server_path)
        assert spec is not None and spec.loader is not None
        srv_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(srv_mod)

        predict_calls: list[dict[str, object]] = []

        class _FakeCrossEncoder:
            def __init__(self, *_a: object, **_kw: object) -> None:
                pass

            def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
                predict_calls.append({"pairs": pairs, "kwargs": kwargs})
                return [float(len(d)) for _q, d in pairs]

        with (
            patch.object(srv_mod, "CrossEncoder", _FakeCrossEncoder),
            patch.object(srv_mod.torch.cuda, "is_available", return_value=False),
        ):
            app = srv_mod.build_app(
                model_name="Qwen/Qwen3-Reranker-0.6B",
                max_length=1024,
                multi_gpu=False,
                default_instruct="Default server instruct",
            )
            with TestClient(app) as client:
                h = client.get("/health").json()
                self.assertEqual(h["default_instruct"], "Default server instruct")

                # Per-request lowercase `instruct` + `max_length` override
                r1 = client.post(
                    "/rerank",
                    json={
                        "pairs": [["q1", "abcd"]],
                        "instruct": "Custom local instruct",
                        "max_length": 2048,
                    },
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["instruct"], "Custom local instruct")
                self.assertEqual(r1.json()["max_length"], 2048)
                self.assertEqual(predict_calls[-1]["kwargs"]["prompt"], "Custom local instruct")  # type: ignore[index]
                self.assertEqual(
                    predict_calls[-1]["kwargs"]["processing_kwargs"],  # type: ignore[index]
                    {"text": {"max_length": 2048}},
                )

                # Capitalized `Instruct` alias + gzip request body
                gz_body = _gzip.compress(
                    json.dumps(
                        {"pairs": [["q1", "ab"]], "Instruct": "Upper Instruct"}
                    ).encode("utf-8")
                )
                r2 = client.post(
                    "/rerank",
                    content=gz_body,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Encoding": "gzip",
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["instruct"], "Upper Instruct")
                self.assertEqual(predict_calls[-1]["kwargs"]["prompt"], "Upper Instruct")  # type: ignore[index]
                self.assertNotIn("processing_kwargs", predict_calls[-1]["kwargs"])  # type: ignore[arg-type]

                # Omitted `instruct` falls back to server default
                r3 = client.post("/rerank", json={"pairs": [["q1", "abc"]]})
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(r3.json()["instruct"], "Default server instruct")
                self.assertEqual(predict_calls[-1]["kwargs"]["prompt"], "Default server instruct")  # type: ignore[index]

                # Invalid non-string `instruct` returns 422
                r4 = client.post("/rerank", json={"pairs": [["q1", "abc"]], "instruct": 123})
                self.assertEqual(r4.status_code, 422)


if __name__ == "__main__":
    unittest.main()
