import logging

from settings import Settings
from src.context import Context
from src.latency import LatencyStats
from src.runner import Runner

log = logging.getLogger(__name__)


class RescoringPhase:
    """P4 (E2): change only rescoring_strategy, warm and cold, against exact dense search."""

    NAME = "p4"
    STRATEGIES = ("by_segment", "by_shard")

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)
        self.sweep = [float(v) for v in settings.oversampling_sweep.split(",")]

    def run(self) -> None:
        runner = Runner(self.context)
        try:
            records = self.warm(runner)
            cold = self.cold(runner)
        finally:
            self.context.store.wait_server()
            self.context.store.set_rescoring(self.settings.collection, "by_segment")
        runner.save_summary(records, cold=cold, oversampling=self.sweep)

    def searches(self, runner: Runner, oversampling: float):
        search = runner.searcher
        return {"dense": lambda d, t: search.dense(d, oversampling),
                "hybrid": lambda d, t: search.hybrid(d, t, oversampling)}

    def warm(self, runner: Runner) -> list[dict]:
        records = [runner.run("exact_dense", lambda d, t: runner.searcher.exact_dense(d))]
        for strategy in self.STRATEGIES:
            self.context.store.set_rescoring(self.settings.collection, strategy)
            for over in self.sweep:
                for branch, search in self.searches(runner, over).items():
                    before = self.context.monitor.disk_reads()
                    record = runner.run(f"{branch}_{strategy}_os{over:g}", search)
                    after = self.context.monitor.disk_reads()
                    record.update(branch=branch, strategy=strategy, oversampling=over,
                                  disk_read_bytes=after[0] - before[0], disk_read_operations=after[1] - before[1])
                    if branch == "dense":
                        record["versus_exact"] = runner.compare("exact_dense", record["name"])
                    if strategy == "by_shard":
                        record["versus"] = runner.compare(f"{branch}_by_segment_os{over:g}", record["name"])
                    records.append(record)
        return records

    def cold(self, runner: Runner) -> list[dict]:
        store, monitor, name = self.context.store, self.context.monitor, self.settings.collection
        rows = []
        for trial in range(self.settings.cold_trials):
            for strategy in self.STRATEGIES:
                for over in self.sweep:
                    for branch, search in self.searches(runner, over).items():
                        store.set_rescoring(name, strategy)
                        with self.context.step("cold restart", branch=branch, strategy=strategy, oversampling=over):
                            monitor.restart_cold()
                            store.wait_server()
                            store.wait_green(name, settle=3, accept=("green", "grey"))
                            monitor.wait_idle()
                        searches = {q: (lambda v=v: search(*v)) for q, v in runner.vectors().items()}
                        before = monitor.disk_reads()
                        _, latency = LatencyStats(1).measure(searches, warmup=False)
                        after = monitor.disk_reads()
                        row = {"trial": trial, "branch": branch, "strategy": strategy, "oversampling": over,
                               "latency": latency, "disk_read_bytes": after[0] - before[0],
                               "disk_read_operations": after[1] - before[1]}
                        log.info("[p4] COLD %s %s os=%g read=%.1f MB ops=%d p50=%.1fms p95=%.1fms", branch,
                                 strategy, over, row["disk_read_bytes"] / 1e6, row["disk_read_operations"],
                                 latency["p50_ms"], latency["p95_ms"])
                        rows.append(row)
        return rows
