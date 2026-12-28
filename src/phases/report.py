import json
import logging

from settings import Settings
from src.charts import Charts
from src.context import Context
from src.html_report import HtmlReport

log = logging.getLogger(__name__)


class ReportPhase:
    """P6: tables, charts and findings, built only from saved result files."""

    NAME = "p6"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)
        self.charts = Charts(self.context.writer.folder)

    def load(self, phase: str, name: str = "summary") -> dict:
        path = self.settings.results_dir / phase / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run phase {phase} first")
        return json.loads(path.read_text())

    @staticmethod
    def table(header: list[str], rows: list[list]) -> str:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])

    def run(self) -> None:
        with self.context.step("build report"):
            versions = self.load("p0", "verify")["versions"] if (self.settings.results_dir / "p0").exists() else {}
            ingest, base = self.load("p1"), self.load("p2")
            cut, rescore, diagnosis = self.load("p3"), self.load("p4"), self.load("p5")
            sections = [
                "# Qdrant 1.21 hybrid search: does reading less lose anything that matters?",
                "Generated from the files in `results/`. Versions: "
                + (", ".join(f"{k} {v}" for k, v in versions.items()) or "see P0"),
                self.findings(ingest, base, cut, rescore, diagnosis),
                self.ingestion(ingest), self.baseline(base), self.sparse_cut(cut),
                self.rescoring(rescore), self.diagnosis(diagnosis), self.limits(),
            ]
            path = self.context.writer.folder / "report.md"
            markdown = "\n\n".join(sections) + "\n"
            path.write_text(markdown)
            # The verdict text was written from the main run, so other runs get tables only.
            verdicts = self.verdicts(cut, rescore, diagnosis) if self.settings.run_tag == "main" else []
            HtmlReport(self.context.writer.folder).write(markdown, verdicts)
        log.info("report written to %s", path)

    @staticmethod
    def signed(difference: dict) -> str:
        low, high = difference["ci95"]
        return f"{difference['mean']:+.4f} [{low:+.4f}, {high:+.4f}]"

    def quality_row(self, record: dict) -> list:
        m, latency = record["mean"], record.get("latency", {})
        keys = ("ndcg@10", "ndcg@100", "mrr@10", "map@100", "precision@10", "recall@10", "recall@100",
                "hit@1", "hit@10", "judged@10")
        return [record["name"], *(f"{m[k]:.4f}" for k in keys),
                *(f"{latency[k]:.1f}" if latency else "" for k in ("p50_ms", "p95_ms", "p99_ms"))]

    def quality_table(self, records: list[dict]) -> str:
        return self.table(["run", "nDCG@10", "nDCG@100", "MRR@10", "MAP@100", "P@10", "R@10", "R@100", "Hit@1",
                           "Hit@10", "Judged@10", "p50 ms", "p95 ms", "p99 ms"],
                          [self.quality_row(r) for r in records])

    def loss_table(self, records: list[dict]) -> str:
        rows = []
        for r in records:
            v, lost = r["versus"], r["versus"]["lost"]

            def share(name):
                if not lost["lost_documents"]:
                    return "-"
                low, high = lost[f"{name}_share_ci95"]
                return f"{lost[name]} ({lost[f'{name}_share']:.0%}, {low:.0%}-{high:.0%})"

            rows.append([r["name"], v["baseline"], f"{v['overlap@10']:.3f}", lost["lost_documents"],
                         share("relevant"), share("not_relevant"), share("unjudged"),
                         self.signed(v["difference"]["ndcg@10"]), self.signed(v["difference"]["recall@100"])])
        return self.table(["run", "compared with", "overlap@10", "lost from top 10", "relevant (share, 95% CI)",
                           "not relevant", "unjudged", "ΔnDCG@10 [95% CI]", "Δrecall@100 [95% CI]"], rows)

    def findings(self, ingest, base, cut, rescore, diagnosis) -> str:
        lines = ["## Findings"]
        s = base["sanity"]
        lines.append(f"- Sanity: sparse on `text` queries gives nDCG@10 {s['ndcg@10']:.4f} against a published "
                     f"{s['published']}.")
        for record in cut["runs"]:
            if "versus" not in record:
                continue
            lost, d = record["versus"]["lost"], record["versus"]["difference"]["ndcg@10"]
            lines.append(f"- E1 {record['branch']} cap {record['cap']}: {lost['lost_documents']} documents left the "
                         f"top 10 ({lost['relevant']} relevant, {lost['not_relevant']} not relevant, "
                         f"{lost['unjudged']} unjudged); ΔnDCG@10 {self.signed(d)}.")
        cold = self.cold_means(rescore)
        for over in rescore["oversampling"]:
            a, b = cold.get(("dense", "by_segment", over)), cold.get(("dense", "by_shard", over))
            record = next(r for r in rescore["runs"] if r["name"] == f"dense_by_shard_os{over:g}")
            text = (f"- E2 oversampling {over:g}: by_shard vs by_segment dense ΔnDCG@10 "
                    f"{self.signed(record['versus']['difference']['ndcg@10'])}")
            if a and b and a[0]:
                text += f"; cold disk reads {a[0] / 1e6:.1f} MB → {b[0] / 1e6:.1f} MB ({b[0] / a[0] - 1:+.0%})"
            lines.append(text + ".")
        totals = {c: sum(row[c] for row in diagnosis["causes"]) for c in ("sparse", "dense", "fusion", "truncation")}
        lines.append("- E3: causes of lost relevant documents in hybrid, summed over all settings: "
                     + ", ".join(f"{k} {v}" for k, v in totals.items()) + ".")
        return "\n".join(lines)

    def verdicts(self, cut: dict, rescore: dict, diagnosis: dict) -> list[dict]:
        by = {r["name"]: r for r in cut["runs"]}
        runs = {r["name"]: r for r in rescore["runs"]}
        cold = self.cold_means(rescore)

        def lost(cap, key):
            return " / ".join(str(by[f"{b}_{cap}"]["versus"]["lost"][key]) for b in ("sparse", "hybrid"))

        def delta(cap, branch):
            return self.signed(by[f"{branch}_{cap}"]["versus"]["difference"]["ndcg@10"])

        def saved(branch):
            return ", ".join(f"{1 - cold[branch, 'by_shard', o][0] / cold[branch, 'by_segment', o][0]:.0%}"
                             for o in rescore["oversampling"])

        def p50(strategy):
            return " / ".join(f"{runs[f'dense_{strategy}_os{o:g}']['latency']['p50_ms']:.1f}"
                              for o in rescore["oversampling"])

        def deep(strategy):
            return " / ".join(f"{runs[f'dense_{strategy}_os{o:g}']['mean']['ndcg@100']:.4f}"
                              for o in rescore["oversampling"])

        rows = diagnosis["lost_relevant_documents"]
        causes = {c: sum(r["cause"] == c for r in rows) for c in ("sparse", "dense", "fusion", "truncation")}
        return [
            {"title": "E1: approximate sparse search (`max_sparse_dims`)",
             "question": "Are the results lost by cutting relevant, or unimportant?",
             "verdict": "Many are relevant, but down to cap 32 the top 10 stays about as good because other documents "
                        "fill the gap. At this corpus size I would not cut: there is little speed to gain.",
             "evidence": [
                 f"Relevant documents lost from the top 10 (sparse / hybrid): cap 64 {lost(64, 'relevant')}, "
                 f"cap 32 {lost(32, 'relevant')}, cap 8 {lost(8, 'relevant')}.",
                 f"Sparse nDCG@10 change with 95% CI: cap 32 {delta(32, 'sparse')}, cap 16 {delta(16, 'sparse')}, "
                 f"cap 8 {delta(8, 'sparse')}. Only cap 8 is clearly worse.",
                 f"Sparse p50 latency: uncut {by['sparse_uncut']['latency']['p50_ms']:.1f} ms, cap 32 "
                 f"{by['sparse_32']['latency']['p50_ms']:.1f} ms, cap 8 {by['sparse_8']['latency']['p50_ms']:.1f} ms.",
                 "If you must cut, do not go below 32. An interval that includes zero is not proof of no loss.",
             ]},
            {"title": "E2: per-shard rescoring (`rescoring_strategy`)",
             "question": "How much work is saved, and does quality drop?",
             "verdict": "Use `by_shard` when originals are read from disk. It reads far less and top-10 quality "
                        "did not change.",
             "evidence": [
                 f"Cold disk reads saved at oversampling 1, 2, 4: dense {saved('dense')}; hybrid {saved('hybrid')}.",
                 "nDCG@10 against `by_segment`: unchanged for dense, within 0.0002 for hybrid, and no relevant document left the top 10.",
                 f"Deeper ranking moved very slightly: dense nDCG@100 {deep('by_segment')} (`by_segment`) against "
                 f"{deep('by_shard')} (`by_shard`).",
                 f"Warm dense p50 ms: {p50('by_segment')} (`by_segment`), {p50('by_shard')} (`by_shard`): "
                 "no consistent gain once data is cached.",
             ]},
            {"title": "E3: per-prefetch scores (`with_prefetch_scores`)",
             "question": "Which branch lost a relevant document?",
             "verdict": "Almost always the sparse branch. The feature is useful for debugging, but it returns scores, "
                        "not ranks, so a full diagnosis still needs each branch queried alone.",
             "evidence": [
                 f"{len(rows)} losses across all settings ({len({(r['query_id'], r['doc_id']) for r in rows})} "
                 f"distinct query-document pairs): sparse {causes['sparse']}, fusion {causes['fusion']}, "
                 f"truncation {causes['truncation']}, dense {causes['dense']}.",
                 "Sparse dominating is expected, since E1 changes only the sparse branch. The informative cases are "
                 "fusion and truncation.",
                 "E2 lost no relevant document, so there was nothing to diagnose there.",
             ]},
        ]

    def ingestion(self, ingest: dict) -> str:
        seconds, disk = ingest["ingestion_seconds"], ingest["disk_bytes"]
        components = disk["collection_by_component"]
        corpus = ingest["corpus"]
        disk_rows = [[k, f"{v / 1e6:.1f}"] for k, v in disk.items()
                     if k not in ("collection_by_component", "collection_per_document")]
        return "\n\n".join([
            "## Ingestion, disk and memory",
            f"{ingest['points']} points in {ingest['segments']} segments. Corpus tokens {corpus['tokens']}, "
            f"{corpus['over_token_limit']} documents over the sparse model's token limit, "
            f"{corpus['empty_abstracts']} with empty abstracts. Dense tokens {corpus['dense_tokens']}; "
            f"{corpus['dense_encoded_on_cpu']} long documents were encoded on the CPU and "
            f"{corpus['dense_over_model_context']} exceed the dense model's stated context. Non-zero dimensions per document "
            f"{corpus['document_nonzeros']}, per narrative query {corpus['narrative_query_nonzeros']}.",
            self.table(["step", "seconds"], [[k, f"{v:.1f}"] for k, v in seconds.items()]),
            self.table(["throughput", "per second"],
                       [[k, f"{v:.1f}"] for k, v in ingest["throughput_per_second"].items()]),
            self.table(["query encoding", "mean ms"],
                       [[k, f"{v:.1f}"] for k, v in ingest["query_encode_ms"].items()]),
            self.table(["on disk", "MB"], disk_rows),
            self.table(["collection component", "MB allocated"],
                       [[k, f"{v / 1e6:.2f}"] for k, v in components.items()]),
            f"Collection bytes per document: {disk['collection_per_document']:.0f}. Peak process RAM "
            f"{ingest['memory_bytes']['peak_process'] / 1e9:.2f} GB; container RAM (all collections) "
            f"{ingest['memory_bytes']['container_all_collections'] / 1e9:.2f} GB.",
        ])

    def baseline(self, base: dict) -> str:
        return "## Baseline (uncut, by_segment)\n\n" + self.quality_table(base["runs"])

    def sparse_cut(self, cut: dict) -> str:
        labels = ["uncut", *map(str, cut["caps"])]
        by = {(r["branch"], str(r["cap"] or "uncut")): r for r in cut["runs"]}
        quality = {f"{metric}": {b: [by[b, c]["mean"][key] for c in labels] for b in ("sparse", "hybrid")}
                   for metric, key in (("nDCG@10", "ndcg@10"), ("recall@100", "recall@100"))}
        lost = {branch: {name: [by[branch, str(c)]["versus"]["lost"][key] for c in cut["caps"]]
                         for name, key in (("relevant", "relevant"), ("not relevant", "not_relevant"),
                                           ("unjudged", "unjudged"))}
                for branch in ("sparse", "hybrid")}
        cut_counts = ", ".join(f"cap {c}: {by['sparse', str(c)]['queries_cut']}" for c in cut["caps"])
        return "\n\n".join([
            "## E1: max_sparse_dims",
            f"Longest narrative query: {cut['longest_query_terms']} terms. Queries actually cut: {cut_counts}.",
            self.charts.lines("e1_quality", "E1: quality by max_sparse_dims", labels, quality, "max_sparse_dims"),
            self.charts.bars("e1_lost", "E1: documents lost from the top 10", [str(c) for c in cut["caps"]],
                             lost, "max_sparse_dims", stacked=True),
            self.quality_table(cut["runs"]),
            self.loss_table([r for r in cut["runs"] if "versus" in r]),
        ])

    @staticmethod
    def cold_means(rescore: dict) -> dict:
        grouped: dict = {}
        for row in rescore["cold"]:
            grouped.setdefault((row["branch"], row["strategy"], row["oversampling"]), []).append(row)
        return {key: (sum(r["disk_read_bytes"] for r in rows) / len(rows),
                      sum(r["disk_read_operations"] for r in rows) / len(rows),
                      sum(r["latency"]["p50_ms"] for r in rows) / len(rows),
                      sum(r["latency"]["p95_ms"] for r in rows) / len(rows))
                for key, rows in grouped.items()}

    def rescoring(self, rescore: dict) -> str:
        sweep = rescore["oversampling"]
        cold = self.cold_means(rescore)
        runs = {r["name"]: r for r in rescore["runs"]}
        strategies = ("by_segment", "by_shard")
        panels = {
            "Cold disk reads, dense (MB)": {s: [cold["dense", s, o][0] / 1e6 for o in sweep] for s in strategies},
            "Warm p50, dense (ms)": {
                s: [runs[f"dense_{s}_os{o:g}"]["latency"]["p50_ms"] for o in sweep] for s in strategies},
            "nDCG@10, dense": {s: [runs[f"dense_{s}_os{o:g}"]["mean"]["ndcg@10"] for o in sweep] for s in strategies},
        }
        cold_rows = [[b, s, f"{o:g}", f"{v[0] / 1e6:.1f}", f"{v[1]:.0f}", f"{v[2]:.1f}", f"{v[3]:.1f}"]
                     for (b, s, o), v in cold.items()]
        warm_rows = [[r["name"], f"{r['disk_read_bytes'] / 1e6:.2f}", r["disk_read_operations"]]
                     for r in rescore["runs"] if "disk_read_bytes" in r]
        exact_rows = [[r["name"], f"{r['versus_exact']['overlap@10']:.3f}",
                       r["versus_exact"]["lost"]["lost_documents"], r["versus_exact"]["lost"]["relevant"],
                       self.signed(r["versus_exact"]["difference"]["ndcg@10"])]
                      for r in rescore["runs"] if "versus_exact" in r]
        return "\n\n".join([
            "## E2: rescoring_strategy",
            self.charts.bars("e2_rescoring", "E2: by_segment vs by_shard", [f"{o:g}x" for o in sweep],
                             panels, "oversampling"),
            self.quality_table(rescore["runs"]),
            "### by_shard against by_segment",
            self.loss_table([r for r in rescore["runs"] if "versus" in r]),
            "### Dense against exact dense",
            self.table(["run", "overlap@10", "lost", "relevant lost", "ΔnDCG@10 [95% CI]"], exact_rows),
            "### Cold runs (restart and page cache cleared, one pass over the queries; MB and ops are means over trials, see results/p4 for each trial)",
            self.table(["branch", "strategy", "oversampling", "MB read", "read ops", "p50 ms", "p95 ms"], cold_rows),
            "### Disk reads during warm runs",
            self.table(["run", "MB read", "read ops"], warm_rows),
        ])

    def diagnosis(self, diagnosis: dict) -> str:
        rows = diagnosis["causes"]
        names = ("sparse", "dense", "fusion", "truncation")
        labels = [r["setting"].replace("by_shard ", "shard ") for r in rows]
        chart = self.charts.bars("e3_causes", "E3: why relevant documents left the hybrid top 10", labels,
                                 {"lost relevant documents": {n: [r[n] for r in rows] for n in names}},
                                 "setting", stacked=True)
        return "\n\n".join([
            "## E3: diagnosis", chart,
            self.table(["experiment", "setting", *names],
                       [[r["experiment"], r["setting"], *(r[n] for n in names)] for r in rows]),
            "Causes are applied in order: truncation (outside both branches' candidates), then the changed "
            "branch (its rank got worse or it dropped out), then fusion. Per-document ranks and scores are in "
            "`results/p5/lost_documents.csv`.",
        ])

    def limits(self) -> str:
        return "\n".join([
            "## Limits",
            "- 50 queries from one domain: findings are indicative, not universal.",
            f"- No token limit was added. Documents over {self.settings.long_doc_tokens} tokens were encoded on the CPU "
            f"(GPU memory); some exceed the dense model's stated {self.settings.dense_context_tokens}-token context.",
            "- Qdrant says sparse cutting gives little speedup below 1 million vectors; latency is a side note.",
            f"- p99 comes from 50 queries x {self.settings.repeats} repeats and is noisy.",
            "- Relevant means judgement 1 or higher; unjudged documents count as not relevant in nDCG and recall.",
            "- Docker Desktop on macOS: cold latency is weak evidence, disk reads count guest block reads, and "
            "background activity of other collections on the same server is included.",
            "- The page cache is cleared once per cold run, so later queries can reuse pages read by earlier ones.",
        ])
