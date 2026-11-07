#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the package refuse to run where it may not? Hostnames as data, so this runs anywhere.

Six times today I ran Python on media-server through `rf_run.sh` while believing I was following
the rule that forbids it, and six figures quoted in `VERIFICATION.md` came from those runs. The
rule is now enforced in `Config.__post_init__` rather than remembered.

The refusal is tested by passing hostnames to `host_allowed` and `require_allowed_host` as
ARGUMENTS, not by being on each machine. That is the only way a check on the HPC can prove the
refusal of media-server's hostname, and it is the stronger test anyway: it pins the decision for
every machine at once, including ones that do not exist yet.

`Config()` construction is also exercised against a patched hostname, because the pattern table
being right and the constructor actually consulting it are two different claims. A stale
`__pycache__` made the guard look absent once while it was present in the source, which is
exactly how a guard appears to work when it does not.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa

REFUSED = ("media-server", "hpc-login1", "hpc-login2", "localhost", "laptop",
           "hpc-login2.inv.usc.es", "", "hpc-node", "node8", "my-hpc-node8")
ALLOWED = ("hpc-node8", "hpc-node9", "hpc-gpu1", "hpc-gpu6", "hpc-fat1", "gpu-server",
           "hpc-node8.inv.usc.es")


@contextmanager
def without_override(module):
    """Run the pattern-table assertions with ``ACQAUDIT_ALLOW_HOST`` removed, then put it back.

    `REFUSED` and `ALLOWED` are claims about the PATTERN TABLE, and they are only true while no
    operator override names one of those hosts. Without this, the verdict depended on the
    environment the check happened to run in: with `ACQAUDIT_ALLOW_HOST=media-server` the three
    `media-server` assertions failed, because the guard was correctly no longer refusing a host
    the operator had deliberately allowed. The check was asserting a refusal that had been
    withdrawn on purpose, and reporting it as a defect.

    That is the same disease as the empty-hostname case fixed at `447850a`: a comparison whose
    answer depends on where and how it is run, in a file whose docstring promises the opposite.
    The override is not untested as a result -- it moves to its own group below, where its effect
    is the thing being asserted rather than an unstated precondition.

    Restored rather than dropped, because the operator's setting is not this check's to discard.
    """
    import os

    had = module.HOST_VARIABLE in os.environ
    saved = os.environ.pop(module.HOST_VARIABLE, None)
    try:
        yield saved if had else None
    finally:
        if had:
            os.environ[module.HOST_VARIABLE] = saved
        else:
            os.environ.pop(module.HOST_VARIABLE, None)


@contextmanager
def without_paths(module):
    """Remove the cohort path variables, then put them back.

    Only used to build the negative control below. `Config()` resolves its paths through
    `required_path`, which raises `SystemExit` when a variable is unset -- so this manufactures a
    refusal that is NOT the guard's, which is the one case that can tell a guard-sensitive
    assertion from one that merely catches any exit.
    """
    import os

    names = (module.DATA_VARIABLE, module.CACHE_VARIABLE)
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def refusal_is_the_guards(module, why, hostname) -> bool:
    """Did THIS `SystemExit` come from the host guard rather than from anything else?

    The guard's refusal names the rejected hostname and tells the operator which variable would
    add the machine; no other `SystemExit` on this path mentions `ACQAUDIT_ALLOW_HOST`. Matched on
    those two facts rather than on a sentence, so rewording the message does not break the check
    while a different exception still fails it.
    """
    text = str(why)
    return module.HOST_VARIABLE in text and str(hostname) in text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/host_guard.json")
    args = ap.parse_args()

    from representation_analysis import config as module

    operator_override = os.environ.get(module.HOST_VARIABLE)
    check = Equivalence("host_guard", {"commit": args.commit,
                                       "allowed_patterns": list(module.ALLOWED_HOSTS),
                                       "operator_override": operator_override,
                                       "pattern_table_run_without_override": True})

    if not module.ALLOWED_HOSTS:
        # Release configuration: host checking is disabled so any host may run the package.
        os.environ.setdefault(module.DATA_VARIABLE, str(Path.cwd()))
        os.environ.setdefault(module.CACHE_VARIABLE, str(Path.cwd()))
        for hostname in ("media-server", "hpc-node8", "localhost"):
            check.exact("release host_allowed(%r) is True" % hostname,
                        np.array([module.host_allowed(hostname)]), np.array([True]))
            check.exact("release require_allowed_host(%r) returns host" % hostname,
                        np.array([module.require_allowed_host(hostname)]), np.array([hostname]))
        check.exact("release require_allowed_host('') defaults to localhost",
                    np.array([module.require_allowed_host("")]), np.array(["localhost"]))
        ok = False
        try:
            module.Config()
            ok = True
        except SystemExit:
            ok = False
        check.exact("Config() starts in release configuration when paths are set",
                    np.array([ok]), np.array([True]))
        with without_paths(module):
            exited = False
            try:
                module.Config()
            except SystemExit:
                exited = True
            check.exact("CONTROL paths unset -> Config still exits",
                        np.array([exited]), np.array([True]))
        payload = check.report(args.out)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=1))
        print("wrote %s" % args.out)
        sys.exit(0 if check.passed else 1)

    with without_override(module):
        for hostname in REFUSED:
            check.exact("host_allowed(%r) is False" % hostname,
                        np.array([module.host_allowed(hostname)]), np.array([False]))
            refused, names_it = False, False
            try:
                module.require_allowed_host(hostname)
            except SystemExit as why:
                refused, names_it = True, repr(hostname).strip("'\"") in str(why) or not hostname
            check.exact("require_allowed_host(%r) refuses" % hostname,
                        np.array([refused]), np.array([True]))
            check.exact("the refusal of %r names the host" % hostname,
                        np.array([names_it]), np.array([True]))

        for hostname in ALLOWED:
            check.exact("host_allowed(%r) is True" % hostname,
                        np.array([module.host_allowed(hostname)]), np.array([True]))
            check.exact("require_allowed_host(%r) returns it" % hostname,
                        np.array([module.require_allowed_host(hostname)]), np.array([hostname]))

        # The login node must NOT be reachable by the compute-node pattern. Checked explicitly
        # because ^hpc-node\d+$ and ^hpc-login\d+$ differ by four characters and a looser pattern
        # such as ^hpc- would have allowed both.
        check.exact("no allowed pattern matches a login node",
                    np.array([any(module.host_allowed(h) for h in
                                  ("hpc-login1", "hpc-login2"))]), np.array([False]))

    # The constructor must consult the table, not merely coexist with it. Inside
    # `without_override` for the same reason as the two loops: this asserts what the TABLE makes
    # the constructor do, and with `ACQAUDIT_ALLOW_HOST=media-server` the constructor correctly
    # does NOT refuse that host, so the assertion failed on a guard that was behaving properly.
    import socket

    # The paths are set FIRST, for both cases. They used to be set between the two, so the
    # negative case ran without them: `Config()` died in `required_path` with
    # "ACQAUDIT_DATA is not set" -- a message that never mentions the host guard -- the assertion
    # caught any `SystemExit`, and it went green on every host where the cohort root is not
    # exported. It had been green here for a reason unrelated to what it claims to test, which is
    # this project's own thesis applied to its own check. The check already knew how to do this
    # correctly; it did it for one of the two cases.
    #
    # `os` is imported at module scope. A function-local `import os` here would make the name
    # local to the WHOLE of main(), so the `os.environ.get` above would raise UnboundLocalError
    # -- which it did, once.
    os.environ.setdefault(module.DATA_VARIABLE, str(Path.cwd()))
    os.environ.setdefault(module.CACHE_VARIABLE, str(Path.cwd()))

    with without_override(module):
        real = socket.gethostname
        try:
            socket.gethostname = lambda: "media-server"
            started, refused_by_guard = False, False
            try:
                module.Config()
                started = True
            except SystemExit as why:
                started = False
                refused_by_guard = refusal_is_the_guards(module, why, "media-server")
            check.exact("Config() refuses on media-server's hostname",
                        np.array([started]), np.array([False]))
            # The assertion that makes the one above mean something: not merely that construction
            # failed, but that the GUARD is what failed it.
            check.exact("and the refusal is the guard's, not another SystemExit",
                        np.array([refused_by_guard]), np.array([True]))

            socket.gethostname = lambda: "hpc-node8"
            ok = False
            try:
                module.Config()
                ok = True
            except SystemExit:
                ok = False
            check.exact("Config() starts on a compute node's hostname",
                        np.array([ok]), np.array([True]))
        finally:
            socket.gethostname = real

    # ---- the negative control ------------------------------------------------------------------
    # A guard-sensitive assertion has to be capable of saying NO. Two arms, same hostname, so the
    # only thing that varies is what caused the exit:
    #
    #   paths set,   guard satisfied  -> no refusal at all
    #   paths unset, guard satisfied  -> a refusal that is NOT the guard's
    #
    # The first arm subsumes the separate "the override DOES reach the constructor" assertion
    # added at `d1ffab7`, which was the same setup and the same claim; it is removed rather than
    # asserted twice, since two comparisons of one fact report a coverage the check does not have.
    #
    # The second arm is the one that matters. It is the exact configuration the old assertion
    # passed under, and `refusal_is_the_guards` must return False there. Without this the fix is
    # unfalsifiable in the same way the defect was: a green that proves nothing.
    with without_override(module):
        os.environ[module.HOST_VARIABLE] = "media-server"
        real = socket.gethostname
        try:
            socket.gethostname = lambda: "media-server"

            allowed = False
            try:
                module.Config()
                allowed = True
            except SystemExit:
                allowed = False
            check.exact("CONTROL paths set and guard satisfied -> no refusal",
                        np.array([allowed]), np.array([True]))

            with without_paths(module):
                exited, was_guards = False, False
                try:
                    module.Config()
                except SystemExit as why:
                    exited = True
                    was_guards = refusal_is_the_guards(module, why, "media-server")
                check.exact("CONTROL paths unset -> Config still exits",
                            np.array([exited]), np.array([True]))
                check.exact("CONTROL and that exit is NOT read as the guard's",
                            np.array([was_guards]), np.array([False]))
        finally:
            socket.gethostname = real

    # ---- the override, asserted as its own effect ---------------------------------------------
    # Its effect used to be an unstated precondition of the two loops above; now it is the thing
    # under test. `media-server` is used deliberately: it is in REFUSED, so these comparisons say
    # what the override DOES rather than merely that it is accepted somewhere.
    with without_override(module):
        # The override takes a HOSTNAME, not a boolean: a flag meaning "allow whatever this is"
        # is the thing an allowlist exists to prevent.
        os.environ[module.HOST_VARIABLE] = "1"
        check.exact("the override refuses a boolean",
                    np.array([module.host_allowed("some-new-box")]), np.array([False]))
        os.environ[module.HOST_VARIABLE] = "some-new-box"
        check.exact("the override accepts a named host",
                    np.array([module.host_allowed("some-new-box")]), np.array([True]))

        # It overrides the pattern table for a host the table refuses, and only for that host.
        os.environ[module.HOST_VARIABLE] = "media-server"
        check.exact("the override allows a host the pattern table refuses",
                    np.array([module.host_allowed("media-server")]), np.array([True]))
        check.exact("and require_allowed_host returns that host",
                    np.array([module.require_allowed_host("media-server")]),
                    np.array(["media-server"]))
        check.exact("the override names ONE host, not a family",
                    np.array([module.host_allowed("media-server-2")]), np.array([False]))
        check.exact("an unrelated refused host is still refused under it",
                    np.array([module.host_allowed("hpc-login1")]), np.array([False]))

        # The override must not authorise an EMPTY hostname. This pins the second of the two
        # faults fixed at `447850a`: the membership test is `value in (hostname, short)`, so an
        # empty value against an empty hostname matched, and an empty hostname is the unexpanded
        # shell variable `required_path` exists to refuse.
        check.exact("the override does not authorise an empty hostname",
                    np.array([module.host_allowed("")]), np.array([False]))
        os.environ[module.HOST_VARIABLE] = ""
        check.exact("an EMPTY override authorises nothing",
                    np.array([module.host_allowed("media-server")]), np.array([False]))
        check.exact("an empty override does not authorise an empty hostname",
                    np.array([module.host_allowed("")]), np.array([False]))

    # Removing the override restores the pattern table, which is what makes the two loops above
    # a statement about the table rather than about this process's environment.
    with without_override(module):
        check.exact("without the override, media-server is refused again",
                    np.array([module.host_allowed("media-server")]), np.array([False]))

    payload = check.report(args.out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1))
    print("wrote %s" % args.out)
    sys.exit(0 if check.passed else 1)


if __name__ == "__main__":
    main()
