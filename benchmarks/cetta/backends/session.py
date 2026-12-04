"""A CeTTa session (../metta/serve.metta): one call per input line, one (serve-reply ...) line back.

The reasoners in this directory need three things from outside this repository, found through the environment:

- ``CETTA``: the CeTTa binary (default: ``cetta`` on the PATH);
- ``PROBMETTA_DIR``: a checkout of github.com/Habush/ProbMeTTa, for the exact CTV library;
- ``PLN_DIR``: a checkout of github.com/trueagi-io/PLN, for the PLN reasoners.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
REPLY = '(serve-reply '


def cetta() -> str:
    return os.environ.get('CETTA') or shutil.which('cetta') or 'cetta'


def _checkout(variable: str, what: str, marker: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f'set {variable} to {what}')
    path = Path(value).expanduser().resolve()
    if not (path / marker).is_file():
        raise RuntimeError(f'{variable}={value} holds no {marker}; it should be {what}')
    return path


def lib_pln() -> str:
    """lib_pln of the PLN checkout, as an import path."""
    return str(_checkout('PLN_DIR', 'a checkout of github.com/trueagi-io/PLN', 'lib_pln.metta') / 'lib_pln')


def exact_library() -> list[str]:
    """The exact CTV library's imports, in order: ProbMeTTa's BDDs, its lib_prob with tabling, the library.

    The tabled lib_prob is generated from the checkout's lib_prob.metta: the session imports lib_bdd itself, the
    checkout's general prob-goal becomes prob-goal-raw, and ../metta/prob_tabling.metta follows, whose prob-goal
    tables ground goals and proves them with prob-goal-raw."""
    probmetta = _checkout('PROBMETTA_DIR', 'a checkout of github.com/Habush/ProbMeTTa', 'lib_prob.metta')
    text = (probmetta / 'lib_prob.metta').read_text()
    for old, new in (('!(import! &self (library lib_bdd))', ';; lib_bdd is imported before this file'),
                     ('(= (prob-goal $goal $trace)', '(= (prob-goal-raw $goal $trace)')):
        if text.count(old) != 1:
            raise RuntimeError(f'{probmetta / "lib_prob.metta"} does not hold {old!r} exactly once: '
                               'it differs from the ProbMeTTa this library was written for')
        text = text.replace(old, new)
    text = text.rstrip('\n') + '\n\n' + (WORKSPACE / 'metta' / 'prob_tabling.metta').read_text()
    generated = WORKSPACE / 'generated'
    generated.mkdir(exist_ok=True)
    target = generated / 'lib_prob_tabled.metta'
    if not target.is_file() or target.read_text() != text:
        # several sessions may start at once (one per corner): write whole, then rename
        with tempfile.NamedTemporaryFile('w', dir=generated, suffix='.tmp', delete=False) as out:
            out.write(text)
        os.replace(out.name, target)
    return [str(probmetta / 'lib_bdd'), str(target.with_suffix('')), str(WORKSPACE / 'metta' / 'ctv_exact')]


class CettaSession:
    def __init__(self, *imports: str, record: str | None = None):
        self.process = subprocess.Popen(
            [cetta(), '--lang', 'petta', '--profile', 'extended', str(WORKSPACE / 'metta' / 'serve.metta')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._log = open(record, 'w') if record else None
        for library in imports:
            self.call(f'(import! &self {library})')

    def call(self, source: str) -> str:
        """Send one call; return its reply line. Lines the library prints meanwhile are skipped."""
        if self._log:
            self._log.write(source + '\n')
            self._log.flush()
        self.process.stdin.write(source + '\n')
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f'CeTTa session ended (exit {self.process.poll()}) at: {source[:200]}')
            if line.startswith(REPLY):
                return line
