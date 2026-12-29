"""What the programs say while they work, on the error stream. Results are printed, not logged.

Each module has log = logging.getLogger(__name__) and never decides where the lines go: whoever
starts the program does, by calling setup(). A program that only imports the package stays quiet.
"""
import logging


def setup(level: int = logging.INFO) -> None:
    """Show the lines of this package, and leave those of other packages as they are."""
    logger = logging.getLogger("match_vision")
    logger.setLevel(level)
    if not logger.handlers:  # a second call must not print every line twice
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
