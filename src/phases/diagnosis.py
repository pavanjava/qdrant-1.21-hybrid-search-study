import csv
import logging
from collections import Counter

from settings import Settings
from src.context import Context
from src.runner import Runner

log = logging.getLogger(__name__)


class DiagnosisPhase:
    """P5 (E3): for every relevant document lost from the hybrid top 10, find the responsible stage."""

    NAME = "p5"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)

    def run(self) -> None:
        s = self.settings
        self.runner = Runner(self.context)
        terms = [len(i) for i, _ in self.runner.sparse["narrative"]]
        base = {"strategy": "by_segment", "oversampling": s.oversampling, "cap": None}
        pairs = [("E1", f"cap={cap}", "sparse", base, {**base, "cap": cap})
                 for cap in map(int, s.sparse_caps.split(",")) if cap < max(terms)]
        for over in map(float, s.oversampling_sweep.split(",")):
            old = {**base, "oversampling": over}
            pairs.append(("E2", f"by_shard os={over:g}", "dense", old, {**old, "strategy": "by_shard"}))
        rows = []
        try:
            for experiment, label, changed_branch, old, new in pairs:
                with self.context.step(f"diagnose {experiment} {label}"):
                    rows += self.diagnose(experiment, label, changed_branch, old, new)
        finally:
            self.context.store.set_rescoring(s.collection, "by_segment")
        self.save(rows, pairs)

    def collect(self, config: dict) -> dict:
        """Hybrid results with per-prefetch scores, plus each branch alone to get ranks."""
        self.context.store.set_rescoring(self.settings.collection, config["strategy"])
        search, over, cap = self.runner.searcher, config["oversampling"], config["cap"]
        depth, out = self.settings.rank_depth, {}
        for query, (dense, sparse) in self.runner.vectors().items():
            out[query] = {
                "hybrid": search.hybrid(dense, sparse, over, cap, with_branches=True),
                "branches": [
                    (self.ranks(search.sparse(sparse, cap)), self.ranks(search.sparse(sparse, cap, depth))),
                    (self.ranks(search.dense(dense, over)), self.ranks(search.dense(dense, over, depth))),
                ],
            }
        return out

    @staticmethod
    def ranks(hits) -> dict[int, tuple[int, float]]:
        return {h.id: (rank, h.score) for rank, h in enumerate(hits, 1)}

    def diagnose(self, experiment, label, changed_branch, old, new) -> list[dict]:
        before, after = self.collect(old), self.collect(new)
        ids, rows = self.runner.doc_ids, []
        for query, was in before.items():
            kept = {h.id for h in after[query]["hybrid"][:10]}
            judged = self.runner.qrels[query]
            final = {h.id: (rank, h) for rank, h in enumerate(after[query]["hybrid"], 1)}
            for hit in was["hybrid"][:10]:
                if hit.id in kept or judged.get(ids[hit.id], 0) < 1:
                    continue
                row = {"experiment": experiment, "setting": label, "query_id": query, "doc_id": ids[hit.id],
                       "relevance": judged[ids[hit.id]],
                       "new_hybrid_rank": final[hit.id][0] if hit.id in final else None}
                ranks = {}
                for index, branch in enumerate(("sparse", "dense")):
                    for when, data in (("old", was), ("new", after[query])):
                        near, deep = data["branches"][index]
                        ranks[branch, when] = near.get(hit.id)
                        found = near.get(hit.id) or deep.get(hit.id)
                        row[f"{branch}_{when}_rank"] = found[0] if found else None
                        row[f"{branch}_{when}_score"] = found[1] if found else None
                scores = final[hit.id][1].branches if hit.id in final else None
                row["new_prefetch_sparse"], row["new_prefetch_dense"] = scores or (None, None)
                row["cause"] = self.cause(ranks, changed_branch)
                rows.append(row)
        log.info("[p5] %s %s: %d relevant documents lost, causes %s", experiment, label, len(rows),
                 dict(Counter(r["cause"] for r in rows)))
        return rows

    @staticmethod
    def cause(ranks: dict, changed: str) -> str:
        if ranks["sparse", "new"] is None and ranks["dense", "new"] is None:
            return "truncation"
        was, now = ranks[changed, "old"], ranks[changed, "new"]
        if was is not None and (now is None or now[0] > was[0]):
            return changed
        return "fusion"

    def save(self, rows: list[dict], pairs) -> None:
        counts = [{"experiment": e, "setting": label,
                   **{c: sum(r["cause"] == c for r in rows if (r["experiment"], r["setting"]) == (e, label))
                      for c in ("sparse", "dense", "fusion", "truncation")}}
                  for e, label, *_ in pairs]
        self.context.writer.save("summary", {"causes": counts, "lost_relevant_documents": rows})
        if rows:
            with open(self.context.writer.folder / "lost_documents.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
