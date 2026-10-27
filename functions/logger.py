
import sys
from pathlib import Path
from datetime import datetime


class Tee:
    """A kiírt szöveget egyszerre küldi a konzolra és egy fájlba."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(
            getattr(stream, "isatty", lambda: False)()
            for stream in self.streams
        )


def start_logging(log_dir="logs"):
    """A konzolkimenet mentésének elindítása."""

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = open(
        log_path / f"run_{timestamp}.txt",
        "a",
        encoding="utf-8",
        buffering=1
    )

    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    print(f"Log file: {log_path / f'run_{timestamp}.txt'}")

    return log_file
