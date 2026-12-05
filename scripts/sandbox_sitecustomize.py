"""Resource limits for model-generated code (installed as ``sitecustomize.py`` in the vLLM env).

The vendored graders and verifiers execute generated programs with
``subprocess.run([sys.executable, "-I", ...] / ["-c", src] / [tmp_script])`` and a wall-clock
timeout. There is no container sandbox on this instance, so ``scripts/as_grader.sh`` runs the
whole grading process as the unprivileged ``grader`` user and sets ``LOOPED_SANDBOX_LIMITS=1``;
this module then caps every *generated-code* child interpreter:

  * address space  4 GiB      (RLIMIT_AS)
  * CPU time       30 s       (RLIMIT_CPU; the graders' wall-clock timeouts are 3.5-12 s)
  * file size      64 MiB     (RLIMIT_FSIZE)
  * processes      4096 tasks (RLIMIT_NPROC; see below)
  * core dumps     0

A child is "generated code" when its ``argv[0]`` is ``-c`` (inline source) or a script outside
the repository / toolchain (the graders write solutions to temp dirs). The main evaluation
process (a repository script), its ``--worker`` re-invocations and ``multiprocessing`` spawn
children (``--multiprocessing-fork``) are left untouched, since the vLLM engine needs an
unbounded address space for CUDA.

This file is a no-op unless ``LOOPED_SANDBOX_LIMITS=1`` is set.
"""
import os
import sys

if os.environ.get("LOOPED_SANDBOX_LIMITS") == "1":
    _argv = list(getattr(sys, "argv", []) or [])
    _a0 = _argv[0] if _argv else ""
    _trusted_prefixes = tuple(
        p for p in (os.environ.get("LOOPED_SANDBOX_TRUSTED", ""), sys.prefix, sys.base_prefix) if p
    )
    _is_mp_child = "--multiprocessing-fork" in _argv
    _inline = _a0 == "-c"
    _script_trusted = bool(_a0) and (
        _a0.startswith(_trusted_prefixes) or os.path.abspath(_a0).startswith(_trusted_prefixes)
    )
    if not _is_mp_child and (_inline or (_a0 not in ("", "-m") and not _script_trusted)):
        import resource

        def _cap(name: str, value: int) -> None:
            rl = getattr(resource, name, None)
            if rl is None:
                return
            try:
                soft, hard = resource.getrlimit(rl)
                new_hard = value if hard == resource.RLIM_INFINITY else min(hard, value)
                resource.setrlimit(rl, (new_hard, new_hard))
            except (ValueError, OSError):
                pass

        _cap("RLIMIT_AS", 4 * 1024**3)
        _cap("RLIMIT_CPU", 30)
        _cap("RLIMIT_FSIZE", 64 * 1024**2)
        # RLIMIT_NPROC is checked at clone() against the number of tasks (threads included) of the REAL
        # UID, not of this process: every vLLM engine the grader user runs holds ~630 threads, so a 1024
        # cap made a generated program's own thread/fork fail with EAGAIN whenever two grader jobs were
        # alive (and the grading then scored it wrong). 16384 equals the uid-wide `ulimit -u` set by
        # scripts/as_grader.sh, which remains the fork-bomb cap (4096 was exceeded by six rollout
        # shards plus two benchmark engines plus the teacher, each engine ~630 threads).
        _cap("RLIMIT_NPROC", 16384)
        _cap("RLIMIT_CORE", 0)
        # One BLAS/OpenMP thread for generated code. On this 256-core host a bare `import numpy` otherwise
        # starts ~256 OpenBLAS threads per test process; they count against the uid-wide task budget above
        # (this is what made every HumanEval+/MBPP+ test, whose EvalPlus harness imports numpy, fail under
        # the old 1024 cap while a second grader job was alive) and they are useless for unit tests.
        for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(_v, "1")
        os.environ["LOOPED_SANDBOX_APPLIED"] = "1"
