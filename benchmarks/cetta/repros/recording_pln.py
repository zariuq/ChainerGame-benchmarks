"""The published PLN reasoner (pln_probes_backend) with its CeTTa session recorded: every call it sends, one per line,
to $PLN_RECORD, for pln_round_replay.py. Run it with --backend-path ../backends --backend-path <this directory>."""
import os

import pln_probes_backend
from session import CettaSession


class RecordingPLN(pln_probes_backend.PatrickPLN):
    def _start(self) -> None:
        super()._start()
        self.session.process.kill()
        self.session = CettaSession(self.library, pln_probes_backend.GLUE, record=os.environ["PLN_RECORD"])
        if self.queues:
            self.session.call(f"(pln-set-queue-floor {int(self.queues)})")
