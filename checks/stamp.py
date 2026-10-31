# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Which tree and which machine produced a check report.

A result carries its provenance and a check did not. `Config.provenance()` stamps every cache and
every lane result with its commit and its host, so a lane number can be placed at a commit by
reading the artefact. Check reports went out with neither, and on 28 October the integrator could
not reproduce two of them -- the data root is on another machine -- and found that the reports
themselves could not say they had run at the tip. "The checks passed at that commit" was a claim
in a message with nothing in the artefact to corroborate it, which makes it the same failure as a
run believed to be on the HPC that was on media-server: the record of where something happened
was a memory rather than a field.

So the stamp is taken here, by the check, at the moment it writes. Three things it must do:

**Read git in the tree the CODE came from, not in the current directory.** A check is run from
wherever is convenient, and two worktrees of this repository are checked out on the same host at
once. `git rev-parse HEAD` in the caller's cwd can name a different commit than the file being
executed -- or fail outright, outside any repository -- and a confidently wrong commit is worse
than a missing one.

**Report dirt, not only the commit.** A commit beside a result from a modified tracked file names
code that did not run. `clean_source` is the field that makes the commit mean something, and it is
reported rather than enforced: `Config.require_clean_source()` is the lane's precondition, but a
check that refuses to run on a dirty tree cannot be used to investigate one.

**Never fail.** Every lookup is recorded as its failure text if it raises. A check that lost its
measurement because provenance was unavailable has traded the result for the label.
"""

from __future__ import annotations

import datetime as _datetime
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
"""The repository this file lives in. The anchor for every git question below."""


def _git(*arguments: str, strip: bool = True) -> str:
    """`strip=False` for anything column-oriented. `git status --porcelain` puts the staged status
    in column 1 and the unstaged status in column 2, so an unstaged modification begins with a
    SPACE -- and stripping the output removes it from the first line only, after which the
    conventional `line[3:]` takes one character too many and the first dirty file is reported
    under a name that does not exist. `Config.repository()` strips, and has the same off-by-one."""
    try:
        done = subprocess.run(["git", "-C", str(TREE), *arguments],
                              capture_output=True, text=True, timeout=20, check=True)
        return done.stdout.strip() if strip else done.stdout
    except Exception as why:  # noqa: BLE001 - the failure text is the datum
        return "unavailable (%s)" % type(why).__name__


def repository() -> dict:
    """The checkout, keyed the way `Config.repository()` keys it so the two can be compared."""
    lines = [line for line in _git("status", "--porcelain", strip=False).splitlines()
             if line.strip()]
    tracked = [line for line in lines if not line.startswith("??")]
    return {"worktree": _git("rev-parse", "--show-toplevel"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": _git("rev-parse", "HEAD"),
            "commit_short": _git("rev-parse", "--short=12", "HEAD"),
            "describes": _git("log", "-1", "--format=%s"),
            "committed_at": _git("log", "-1", "--format=%cI"),
            "is_linked_worktree": _git("rev-parse", "--git-common-dir") != _git("rev-parse",
                                                                               "--git-dir"),
            "dirty_tracked": len(tracked),
            "dirty_tracked_files": [line[3:] for line in tracked][:20],
            "untracked": len(lines) - len(tracked),
            "clean_source": not tracked}


def environment() -> dict:
    """Which Python environment ran this, DERIVED from the interpreter rather than asked of a
    variable.

    `295a2b7` on `k80/task1-probes` answered the same stamping request and recorded
    `conda_env` from `CONDA_DEFAULT_ENV` or `CONDA_PREFIX`. Its own shipped
    `dift_noise_keying.json`, produced on gpu-server at that commit with `dirty_tracked: 0`,
    records **`"conda_env": null`**: neither variable was set in the producing shell, because the
    environment is invoked by absolute interpreter path rather than activated. The one field it
    had over this module is empty on the exact host it exists to describe, and both the integrator
    and I recommended copying it off the prose before either of us opened the file.

    So this is derived and cannot be null. `sys.prefix` is the environment, whatever the shell
    believes: `<root>/envs/<name>` yields `<name>`, and anything else yields the prefix's own
    basename. The variables are still recorded, but as `variables_set` -- their ABSENCE is the
    datum that would have been misread as a missing environment.
    """
    prefix = Path(sys.prefix).resolve()
    parts = prefix.parts
    name, how = prefix.name, "basename of sys.prefix"
    if "envs" in parts:
        where = len(parts) - 1 - parts[::-1].index("envs")
        if where + 1 < len(parts):
            name, how = parts[where + 1], "sys.prefix under envs/"
    looked_for = ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "MAMBA_DEFAULT_ENV", "MAMBA_ROOT_PREFIX",
                  "MAMBA_EXE", "VIRTUAL_ENV")
    return {"name": name, "derived_from": how, "prefix": str(prefix),
            "executable": str(Path(sys.executable).resolve()),
            "variables_set": {v: os.environ.get(v) for v in looked_for
                              if (os.environ.get(v) or "").strip()},
            "variables_absent": [v for v in looked_for
                                 if not (os.environ.get(v) or "").strip()]}


def machine() -> dict:
    """The host, named the way `Config.machine()` names it."""
    return {"host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version.split()[0], "executable": sys.executable,
            "cpu_count": os.cpu_count(), "environment": environment()}


def stamp(require_clean: bool = False, **extra) -> dict:
    """What a check report must carry to be placed at a commit and on a host by a reader.

    `written_at` is the wall clock of the writing host in UTC. It is the weakest field here and is
    recorded anyway: when a report and a ledger entry disagree about an order of events, the file's
    own idea of when it was written is the only thing that is not a reconstruction.

    `require_clean` is **opt-in and must stay that way.** A caller that asks for it gets a refusal
    instead of a report when a tracked file is modified, which is the right default for a check
    whose report will be handed over. It is not the default here for a reason measured on 28
    October: `check_host_guard` was the one check FAILING, and an unconditional refusal would have
    made the check that found the defect unrunnable on the very tree where the defect is
    investigated. A guard that refuses to be debugged is worse than one that reports its state.
    """
    where = repository()
    if require_clean and not where["clean_source"]:
        raise SystemExit(
            "refusing to stamp: %d tracked file(s) modified in %s on %s, so the commit this "
            "report would record (%s) is not the code that produced it. Commit or discard, or "
            "drop require_clean to investigate:\n  %s"
            % (where["dirty_tracked"], where["worktree"], where["branch"],
               str(where["commit"])[:12], "\n  ".join(where["dirty_tracked_files"])))
    return {"written_at": _datetime.datetime.now(_datetime.timezone.utc).isoformat(timespec="seconds"),
            "argv": list(sys.argv),
            "repository": where,
            "machine": machine(),
            **extra}


def main() -> None:
    """`python checks/stamp.py` prints the stamp, so a drop can record one without a check."""
    import json

    print(json.dumps(stamp(), indent=1))


if __name__ == "__main__":
    main()
