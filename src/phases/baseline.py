import logging

from settings import Settings
from src.context import Context
from src.runner import Runner

log = logging.getLogger(__name__)


class BaselinePhase:
    """P2: uncut, by_segment baseline and the sanity check against Granite's published score."""

    NAME = "p2"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)

    def run(self) -> None:
        s = self.settings
        self.context.store.set_rescoring(s.collection, "by_segment")
        runner = Runner(self.context)
        search, over = runner.searcher, s.oversampling
        records = [
            runner.run("sparse", lambda d, t: search.sparse(t)),
            runner.run("dense", lambda d, t: search.dense(d, over)),
            runner.run("exact_dense", lambda d, t: search.exact_dense(d)),
            runner.run("hybrid", lambda d, t: search.hybrid(d, t, over)),
            runner.run("sparse_text", lambda d, t: search.sparse(t), field="text"),
        ]
        records[1]["versus"] = runner.compare("exact_dense", "dense")
        score = records[-1]["mean"]["ndcg@10"]
        passed = abs(score - s.sanity_ndcg) <= s.sanity_tolerance
        log.info("[p2] SANITY sparse/text ndcg@10=%.4f published=%.3f tolerance=%.3f %s", score,
                 s.sanity_ndcg, s.sanity_tolerance, "PASS" if passed else "FAIL")
        runner.save_summary(records, sanity={"ndcg@10": score, "published": s.sanity_ndcg, "passed": passed})
        if not passed and not s.doc_limit:
            raise ValueError(f"sanity check failed: {score:.4f} is far from {s.sanity_ndcg}")
