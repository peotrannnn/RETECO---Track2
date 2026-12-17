"""Unit tests for Member 1 modules (BM25 indexer/retriever & Gemma 4 Query Rewriter)."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from reteco.config import Settings
from reteco.evaluation.analyzer import (
    build_table1_comparison,
    build_table2_breakdown,
    extract_best_worst_cases,
    find_running_examples,
    generate_analysis_report,
    turn_bucket,
)
from reteco.evaluation.cranfield import run_cranfield_bm25
from reteco.evaluation.eval_runner import (
    aggregate_run_summary,
    evaluate_domain_run,
    validate_trec_file,
)
from reteco.evaluation.trec_io import read_trec_run, write_trec_run
from reteco.indexing.bm25_indexer import BM25Indexer, build_bm25_index
from reteco.main import build_parser
from reteco.models import Document, ProcessedQuery, Turn
from reteco.query_processing.base import load_or_build_queries
from reteco.query_processing.rewriter import (
    LLMQueryRewriter,
    PROMPT_VERSION,
    RewriteResult,
    _clean_rewritten_text,
    _extract_response_parts,
    create_google_rewrite_fn,
    format_rewrite_prompt,
    resolve_qr_model_name,
)
from reteco.retrieval.bm25 import BM25Retriever


_STOPWORDS = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "for", "on", "it"}


def _simple_filtered_analyzer(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if t not in _STOPWORDS]


def _simple_raw_analyzer(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TestMember1Pipeline(unittest.TestCase):
    def test_bm25_indexer_term_stats_reweight_and_retriever(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                project_root=root,
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
                bm25_k1=0.9,
                bm25_b=0.4,
            )
            docs = [
                Document(doc_id="d1", content="FPV drone motor lubrication and bearing care"),
                Document(doc_id="d2", content="ESC calibration for quadcopter drone flight"),
                Document(doc_id="d3", content="Legal contract interpretation in federal court"),
                Document(doc_id="d4", content="the and of"),
            ]
            index_dir = settings.index_dir("drones", "bm25")
            indexer = BM25Indexer(
                settings=settings,
                analyzer_fn=_simple_filtered_analyzer,
                raw_analyzer_fn=_simple_raw_analyzer,
            )
            stats = indexer.build_index(docs, index_dir=index_dir, domain="drones")
            self.assertEqual(stats.doc_count, 4)
            self.assertTrue((index_dir / "term_stats.json").is_file())
            term_stats = json.loads((index_dir / "term_stats.json").read_text(encoding="utf-8"))
            self.assertGreater(term_stats["unique_terms_before"], term_stats["unique_terms_after"])
            self.assertGreater(term_stats["retention_pct"], 0.0)
            self.assertLessEqual(term_stats["retention_pct"], 100.0)
            self.assertIsInstance(term_stats["sample_terms"], list)

            # Cached hit returns identical stats
            cached_stats = indexer.build_index(docs, index_dir=index_dir, domain="drones")
            self.assertEqual(cached_stats.extra["k1"], 0.9)

            # Changing (k1, b) re-weights from bows.pkl without needing raw documents
            tuned_settings = Settings(
                project_root=root,
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
                bm25_k1=1.2,
                bm25_b=0.75,
            )
            reweighted_indexer = BM25Indexer(
                settings=tuned_settings,
                analyzer_fn=_simple_filtered_analyzer,
                raw_analyzer_fn=_simple_raw_analyzer,
            )
            reweighted = reweighted_indexer.build_index(docs, index_dir=index_dir, domain="drones")
            self.assertEqual(reweighted.extra["k1"], 1.2)
            self.assertEqual(reweighted.extra["b"], 0.75)

            retriever = BM25Retriever(
                index_dir=index_dir,
                run_id="test_bm25",
                settings=tuned_settings,
                analyzer_fn=_simple_filtered_analyzer,
            )
            queries = [
                ProcessedQuery(
                    qid="q1",
                    domain="drones",
                    split="train",
                    query_mode="raw",
                    text="drone motor lubrication",
                ),
                ProcessedQuery(
                    qid="q_empty",
                    domain="drones",
                    split="train",
                    query_mode="raw",
                    text="the and",
                ),
            ]
            res = retriever.retrieve(queries, top_k=3)
            self.assertEqual(res["q1"][0].doc_id, "d1")
            self.assertEqual(len(res["q1"]), 3)
            self.assertEqual(len(res["q_empty"]), 3)
            self.assertEqual(res["q_empty"][0].score, 0.0)

            run_path = root / "runs" / "test_bm25" / "drones" / "run.trec"
            write_trec_run(run_path, res, run_id="test_bm25", top_k=3)
            validate_trec_file(run_path)
            parsed = read_trec_run(run_path)
            self.assertEqual(parsed["q1"][0].doc_id, "d1")
            retriever.close()

    def test_lucene_bm25_parity_with_official_baseline(self) -> None:
        from reteco.starter_kit.official_baseline import OfficialBM25

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dom_dir = root / "reteco_data" / "track2_recor" / "drones"
            dom_dir.mkdir(parents=True)
            docs_data = [
                {"doc_id": "d1", "content": "FPV drone brushless motors require bearing lubrication."},
                {"doc_id": "d2", "content": "LiPo battery storage voltage should stay around 3.8V per cell."},
                {"doc_id": "d3", "content": "PID controller tuning stabilizes quadcopter pitch and roll."},
            ]
            corpus_path = dom_dir / "documents.jsonl"
            corpus_path.write_text(
                "\n".join(json.dumps(d) for d in docs_data), encoding="utf-8"
            )
            (dom_dir / "qrels_train.txt").write_text(
                "ex_1_turn_1\t0\td1\t1\n", encoding="utf-8"
            )

            settings = Settings(
                project_root=Path(__file__).resolve().parent.parent,
                reteco_data_dir=root / "reteco_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            index_dir = settings.index_dir("drones", "bm25")
            stats = build_bm25_index(
                domain="drones",
                corpus_path=corpus_path,
                index_dir=index_dir,
                settings=settings,
            )
            self.assertGreater(stats.extra["unique_terms_before"], stats.extra["unique_terms_after"])

            retriever = BM25Retriever(
                index_dir=index_dir, run_id="train_bm25_raw", settings=settings
            )
            query_text = "lubrication for drone motors"
            res = retriever.retrieve(
                [
                    ProcessedQuery(
                        qid="ex_1_turn_1",
                        domain="drones",
                        split="train",
                        query_mode="raw",
                        text=query_text,
                    )
                ],
                top_k=3,
            )
            retriever.close()

            official = OfficialBM25(
                [d["content"] for d in docs_data], [d["doc_id"] for d in docs_data]
            )
            off_scores = official.search([query_text], ["ex_1_turn_1"])["ex_1_turn_1"]
            for doc in res["ex_1_turn_1"]:
                self.assertAlmostEqual(doc.score, off_scores[doc.doc_id], places=6)

            run_path = settings.domain_run_dir("train_bm25_raw", "drones") / "run.trec"
            write_trec_run(run_path, res, run_id="train_bm25_raw", top_k=3)
            m = evaluate_domain_run("train_bm25_raw", "drones", "train", settings=settings)
            self.assertEqual(m["NDCG@10"], 1.0)

    def test_llm_query_rewriter_formatting_cleaning_checkpoint_and_cache(self) -> None:
        self.assertEqual(resolve_qr_model_name("gemma-4"), "gemma-4-31b-it")
        self.assertEqual(resolve_qr_model_name("gemma-4-26b-a4b-it"), "gemma-4-26b-a4b-it")
        self.assertEqual(
            _clean_rewritten_text('Rewritten Query: "FPV motor bearing lubrication"\n'),
            "FPV motor bearing lubrication",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                project_root=root,
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            turns = [
                Turn(
                    qid="ex_1_turn_1",
                    conversation_id="ex_1",
                    turn_id=1,
                    query="How do FPV motors get lubricated?",
                    conversation_history="",
                ),
                Turn(
                    qid="ex_1_turn_2",
                    conversation_id="ex_1",
                    turn_id=2,
                    query="Why shouldn't I oil the windings?",
                    conversation_history="User: How do FPV motors get lubricated?",
                ),
                Turn(
                    qid="ex_1_turn_3",
                    conversation_id="ex_1",
                    turn_id=3,
                    query="What happens if it fails?",
                    conversation_history="User: Why shouldn't I oil the windings?",
                ),
            ]

            self.assertEqual(PROMPT_VERSION, "recor-qr-v2")
            prompt_t1 = format_rewrite_prompt(turns[0], domain="drones")
            self.assertIn("(No previous conversation.)", prompt_t1)
            self.assertNotIn("Quantified Anchor Carryover", prompt_t1)
            prompt_t2 = format_rewrite_prompt(turns[1], domain="drones")
            self.assertIn("Quantified Anchor Carryover (3-6 terms)", prompt_t2)
            self.assertIn("Example 1:", prompt_t2)
            self.assertIn("User: How do FPV motors get lubricated?", prompt_t2)

            calls: list[str] = []

            def flaky_rewrite(prompt: str) -> str:
                calls.append(prompt)
                if "What happens if it fails?" in prompt and len(calls) == 3:
                    raise RuntimeError("Simulated mid-batch interruption")
                if "What happens if it fails?" in prompt:
                    return ""  # triggers safe fallback to original query
                return 'Rewritten Query: "FPV brushless motor stator winding oil damage"'

            rewriter = LLMQueryRewriter(settings=settings, rewrite_fn=flaky_rewrite)
            with self.assertRaises(RuntimeError):
                rewriter.process_batch(turns, domain="drones", split="train")

            # Checkpoint should have saved the first 2 completed turns
            ckpt_path = settings.query_cache_path("drones", "train", "qr").with_suffix(".ckpt.jsonl")
            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(len(calls), 3)

            # Second run resumes from checkpoint without re-calling for turn 1 & turn 2
            resumed = load_or_build_queries(
                domain="drones",
                split="train",
                query_mode="qr",
                turns=turns,
                processor=rewriter,
                settings=settings,
            )
            self.assertEqual(len(calls), 4)  # only 1 additional call for turn 3
            self.assertFalse(ckpt_path.exists())
            self.assertTrue(settings.query_cache_path("drones", "train", "qr").is_file())
            self.assertEqual(
                resumed[1].text, "FPV brushless motor stator winding oil damage"
            )
            self.assertEqual(resumed[0].metadata["prompt_branch"], "T1")
            self.assertEqual(resumed[1].metadata["prompt_branch"], "T2+")
            self.assertEqual(resumed[1].metadata["prompt_version"], "recor-qr-v2")
            self.assertFalse(resumed[1].metadata["fallback"])
            self.assertEqual(resumed[2].text, "What happens if it fails?")
            self.assertTrue(resumed[2].metadata["fallback"])

    def test_analyzer_tables_error_analysis_and_running_example(self) -> None:
        self.assertEqual(turn_bucket("ex_1_turn_1"), "T1")
        self.assertEqual(turn_bucket("ex_1_turn_5"), "T5+")
        self.assertEqual(turn_bucket("ex_1_turn_8"), "T5+")

        parser = build_parser()
        ana_args = parser.parse_args(
            ["analyze", "--runs", "run_a,run_b", "--domain", "drones", "--top-cases", "1"]
        )
        self.assertEqual(ana_args.command, "analyze")
        self.assertEqual(ana_args.top_cases, 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dom_dir = root / "reteco_data" / "track2_recor" / "drones"
            dom_dir.mkdir(parents=True)
            (dom_dir / "documents.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"doc_id": "d1", "content": "Drone motor bearing lubrication guide"}),
                        json.dumps({"doc_id": "d2", "content": "Statute winding oil damage explanation"}),
                        json.dumps({"doc_id": "d3", "content": "Irrelevant filler document"}),
                    ]
                ),
                encoding="utf-8",
            )
            (dom_dir / "benchmark_train.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "ex_1",
                            "turns": [
                                {
                                    "turn_id": 1,
                                    "query": "How to maintain drone motors?",
                                    "conversation_history": "No previous conversation.",
                                    "gold_doc_ids": ["d1"],
                                },
                                {
                                    "turn_id": 2,
                                    "query": "Why does it overheat with oil?",
                                    "conversation_history": "User: How to maintain drone motors?",
                                    "gold_doc_ids": ["d2"],
                                },
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (dom_dir / "qrels_train.txt").write_text(
                "ex_1_turn_1\t0\td1\t1\nex_1_turn_2\t0\td2\t1\n",
                encoding="utf-8",
            )
            settings = Settings(
                project_root=Path(__file__).resolve().parent.parent,
                reteco_data_dir=root / "reteco_data",
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )

            # run_base gets turn 1 right, misses turn 2; run_qr gets both right
            write_trec_run(
                settings.domain_run_dir("train_bm25_raw", "drones") / "run.trec",
                {
                    "ex_1_turn_1": [("d1", 5.0), ("d3", 1.0)],
                    "ex_1_turn_2": [("d3", 5.0), ("d2", 0.5)],
                },
                run_id="train_bm25_raw",
            )
            write_trec_run(
                settings.domain_run_dir("train_bm25_qr", "drones") / "run.trec",
                {
                    "ex_1_turn_1": [("d3", 5.0), ("d1", 1.0)],
                    "ex_1_turn_2": [("d2", 6.0), ("d3", 1.0)],
                },
                run_id="train_bm25_qr",
            )

            for rid in ("train_bm25_raw", "train_bm25_qr"):
                evaluate_domain_run(rid, "drones", "train", settings=settings)
                aggregate_run_summary(rid, ["drones"], "train", settings=settings, write_log=False)

            t1 = build_table1_comparison(["train_bm25_raw", "train_bm25_qr"], settings=settings)
            self.assertEqual(len(t1), 2)

            t2 = build_table2_breakdown(["train_bm25_raw", "train_bm25_qr"], domains=["drones"], settings=settings)
            self.assertEqual(len(t2["per_domain"]), 1)
            self.assertEqual(len(t2["by_turn"]), 5)

            cases = extract_best_worst_cases(
                baseline_run_id="train_bm25_raw",
                target_run_id="train_bm25_qr",
                domains=["drones"],
                split="train",
                top_n_cases=1,
                top_k_docs=2,
                settings=settings,
            )
            self.assertEqual(cases["best_cases"][0]["qid"], "ex_1_turn_2")
            self.assertGreater(cases["best_cases"][0]["delta"], 0.0)
            self.assertEqual(cases["worst_cases"][0]["qid"], "ex_1_turn_1")
            self.assertLess(cases["worst_cases"][0]["delta"], 0.0)

            examples = find_running_examples(
                baseline_run_id="train_bm25_raw",
                target_run_id="train_bm25_qr",
                domains=["drones"],
                split="train",
                top_n=1,
                settings=settings,
            )
            self.assertEqual(examples[0]["qid"], "ex_1_turn_2")
            self.assertTrue(examples[0]["has_coreference"])

            out_dir = root / "reports" / "analysis"
            report = generate_analysis_report(
                run_ids=["train_bm25_raw", "train_bm25_qr"],
                out_dir=out_dir,
                domains=["drones"],
                split="train",
                top_n_cases=1,
                top_k_docs=2,
                settings=settings,
            )
            self.assertTrue(Path(report["json_path"]).is_file())
            self.assertTrue(Path(report["md_path"]).is_file())

    def test_cranfield_bm25_isolated_evaluation(self) -> None:
        real_cranfield = Path(__file__).resolve().parent.parent / "cranfield_data"
        if not (real_cranfield / "documents.jsonl").is_file():
            self.skipTest("cranfield_data not present")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                project_root=Path(__file__).resolve().parent.parent,
                cranfield_data_dir=real_cranfield,
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            metrics = run_cranfield_bm25(
                run_id="cran_bm25_test",
                positive_only=True,
                settings=settings,
                analyzer_fn=_simple_filtered_analyzer,
            )
            self.assertEqual(metrics["evaluation_scope"], "full_dataset_no_k")
            for key in ("MAP", "P", "R", "F1", "Rprec"):
                self.assertIn(key, metrics)
            self.assertFalse((root / "runs" / "summary.json").exists())

    def test_qr_thoughts_extraction_and_metadata_persistence(self) -> None:
        fake_resp = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text="Resolve 'it' to FPV brushless motor bearings.",
                                thought=True,
                            ),
                            SimpleNamespace(
                                text='Rewritten Query: "FPV brushless motor bearing oil damage"',
                                thought=False,
                            ),
                        ]
                    )
                )
            ],
            usage_metadata=SimpleNamespace(thoughts_token_count=42),
            text="fallback text should not override parts",
        )
        extracted = _extract_response_parts(fake_resp)
        self.assertEqual(
            extracted,
            RewriteResult(
                text='Rewritten Query: "FPV brushless motor bearing oil damage"',
                thoughts="Resolve 'it' to FPV brushless motor bearings.",
                thoughts_token_count=42,
            ),
        )

        captured: dict[str, object] = {}

        class _FakeModels:
            def __init__(self) -> None:
                self.calls = 0

            def generate_content(self, *, model, contents, config):
                self.calls += 1
                captured["model"] = model
                captured["contents"] = contents
                captured["config"] = config
                if self.calls == 1:
                    raise RuntimeError("503 UNAVAILABLE temporary spike")
                return fake_resp

        class _FakeClient:
            def __init__(self, api_key: str, **kwargs) -> None:
                captured["api_key"] = api_key
                captured["client_kwargs"] = kwargs
                self.models = _FakeModels()

        logged_warnings: list[str] = []
        with (
            patch("google.genai.Client", _FakeClient),
            patch("reteco.query_processing.rewriter.time.sleep", lambda _s: None),
            patch(
                "reteco.query_processing.rewriter.tqdm.write",
                lambda msg: logged_warnings.append(msg),
            ),
        ):
            fn = create_google_rewrite_fn(
                model_name="gemma-4",
                api_key="test-key",
                thinking_level="HIGH",
                include_thoughts=True,
                max_retries=3,
                timeout_sec=45.0,
            )
            result = fn("test prompt")

        self.assertIsInstance(result, RewriteResult)
        self.assertEqual(captured["model"], "gemma-4-31b-it")
        self.assertEqual(captured["client_kwargs"]["http_options"].timeout, 45000)
        self.assertEqual(len(logged_warnings), 1)
        self.assertIn("[qr][retry]", logged_warnings[0])
        self.assertIn("503 UNAVAILABLE", logged_warnings[0])
        gen_cfg = captured["config"]
        self.assertEqual(gen_cfg.thinking_config.thinking_level, "HIGH")
        self.assertTrue(gen_cfg.thinking_config.include_thoughts)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                project_root=root,
                artifacts_dir=root / "artifacts",
                runs_dir=root / "runs",
                logs_dir=root / "logs",
            )
            turn = Turn(
                qid="ex_2_turn_2",
                conversation_id="ex_2",
                turn_id=2,
                query="Why does it fail?",
                conversation_history="User: How do FPV brushless motor bearings work?",
            )
            rewriter = LLMQueryRewriter(
                settings=settings,
                rewrite_fn=lambda _prompt: extracted,
            )
            saved = load_or_build_queries(
                domain="drones",
                split="train",
                query_mode="qr",
                turns=[turn],
                processor=rewriter,
                settings=settings,
            )
            self.assertEqual(
                saved[0].text, "FPV brushless motor bearing oil damage"
            )
            self.assertEqual(
                saved[0].metadata["thoughts"],
                "Resolve 'it' to FPV brushless motor bearings.",
            )
            self.assertEqual(saved[0].metadata["thoughts_token_count"], 42)
            self.assertTrue(saved[0].metadata["include_thoughts"])

            reloaded = load_or_build_queries(
                domain="drones",
                split="train",
                query_mode="qr",
                turns=[turn],
                processor=None,
                settings=settings,
            )
            self.assertEqual(
                reloaded[0].metadata["thoughts"],
                "Resolve 'it' to FPV brushless motor bearings.",
            )
            self.assertEqual(reloaded[0].metadata["thoughts_token_count"], 42)


if __name__ == "__main__":
    unittest.main()
