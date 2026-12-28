class ExperimentError(Exception):
    """A failure that names the phase and step it happened in."""

    def __init__(self, phase: str, step: str, message: str):
        super().__init__(f"[{phase}] {step}: {message}")
