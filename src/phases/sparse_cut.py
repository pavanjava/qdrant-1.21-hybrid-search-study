import logging

from settings import Settings
from src.context import Context
from src.runner import Runner

log = logging.getLogger(__name__)


class SparseCutPhase:
    """P3 (E1): change only max_sparse_dims, for sparse and hybrid."""

    NAME = "p3"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)

    def run(self) -> None:
        s = self.settings
        self.context.store.set_rescoring(s.collection, "by_segment")
        runner = Runner(self.context)
        search, over = runner.searcher, s.oversampling
        terms = [len(i) for i, _ in runner.sparse["narrative"]]
        caps = [int(c) for c in s.sparse_caps.split(",") if int(c) < max(terms)]
        log.info("[p3] longest query has %d terms, caps to run: %s", max(terms), caps)
        records = []
        for cap in [None, *caps]:
            label = cap or "uncut"
            for branch in ("sparse", "hybrid"):
                if branch == "sparse":
                    record = runner.run(f"sparse_{label}", lambda d, t: search.sparse(t, cap))
                else:
                    record = runner.run(f"hybrid_{label}", lambda d, t: search.hybrid(d, t, over, cap))
                record.update(branch=branch, cap=cap,
                              queries_cut=sum(n > cap for n in terms) if cap else 0)
                if cap:
                    record["versus"] = runner.compare(f"{branch}_uncut", record["name"])
                    lost = record["versus"]["lost"]
                    log.info("[p3] %s cap=%d lost=%d relevant=%d not_relevant=%d unjudged=%d", branch, cap,
                             lost["lost_documents"], lost["relevant"], lost["not_relevant"], lost["unjudged"])
                records.append(record)
        runner.save_summary(records, caps=caps, longest_query_terms=max(terms))
