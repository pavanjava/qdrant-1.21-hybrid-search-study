"""Driver: python main.py --phase p0|p1|p2|p3|p4|p5|p6|all"""
import argparse
import logging
import sys

from settings import Settings
from src.errors import ExperimentError
from src.log import LogSetup
from src.phases.baseline import BaselinePhase
from src.phases.diagnosis import DiagnosisPhase
from src.phases.ingest import IngestPhase
from src.phases.report import ReportPhase
from src.phases.rescoring import RescoringPhase
from src.phases.sparse_cut import SparseCutPhase
from src.phases.verify import VerifyPhase

log = logging.getLogger("main")


class Pipeline:
    """Runs one phase, or every phase in order."""

    PHASES = {p.NAME: p for p in (VerifyPhase, IngestPhase, BaselinePhase, SparseCutPhase,
                                  RescoringPhase, DiagnosisPhase, ReportPhase)}

    def __init__(self, settings: Settings):
        self.settings = settings

    def run(self, choice: str) -> None:
        for name in choice.split(",") if choice != "all" else self.PHASES:
            log.info("=== phase %s: %s", name, self.PHASES[name].__doc__)
            self.PHASES[name](self.settings).run()
            log.info("=== phase %s finished", name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Qdrant 1.21 hybrid search experiment")
    parser.add_argument("--phase", required=True, help="p0..p6, a comma list, or all")
    choice = parser.parse_args().phase
    if choice != "all" and not set(choice.split(",")) <= set(Pipeline.PHASES):
        parser.error(f"unknown phase {choice!r}; choose from {', '.join(Pipeline.PHASES)} or all")
    settings = Settings.load()
    path = LogSetup.configure(settings.log_dir, choice.replace(",", "-"), settings.log_level)
    log.info("log file %s", path)
    log.info("settings %s", settings)
    try:
        Pipeline(settings).run(choice)
    except ExperimentError:
        log.exception("run stopped")
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted by user; finished cache files are kept")
        return 130
    except Exception:
        log.exception("unexpected error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
