import logging
from collections import defaultdict

import ir_datasets

log = logging.getLogger(__name__)


class DatasetLoader:
    """Loads TREC-COVID documents, queries and judgements through ir_datasets."""

    def __init__(self, name: str):
        self.dataset = ir_datasets.load(name)

    def documents(self) -> list[dict]:
        return [{"doc_id": d.doc_id, "title": d.title.strip(), "abstract": d.text.strip()}
                for d in self.dataset.docs_iter()]

    def queries(self) -> list[dict]:
        rows = [q._asdict() for q in self.dataset.queries_iter()]
        return sorted(rows, key=lambda q: int(q["query_id"]))

    def qrels(self) -> dict[str, dict[str, int]]:
        judged: dict[str, dict[str, int]] = defaultdict(dict)
        for row in self.dataset.qrels_iter():
            judged[row.query_id][row.doc_id] = row.relevance
        return dict(judged)
