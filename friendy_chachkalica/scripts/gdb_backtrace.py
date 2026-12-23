"""gdb driver for a native backtrace on a crash of a tracked subprocess.

faulthandler (PYTHONFAULTHANDLER) only prints Python frames, so a segfault deep
in torch/CUDA/TensorRT shows *where in Python* it died, not which library did.
This runs the child under gdb, dumps every thread's native stack on the first
fatal signal, then passes the signal on so faulthandler still prints the Python
stacks, and exits with the child's own status (128+N if a signal killed it).

Used by service.py when FC_GDB_BACKTRACE=1:
    gdb -q -nx -batch -x scripts/gdb_backtrace.py --args python run.py ...
"""

import os
import signal

import gdb

FATAL = "SIGSEGV SIGBUS SIGILL SIGFPE SIGABRT"

# gdb starts the child in a process group of its own (same session), so the
# service's stop signals every group in the session (see _signal_proc). Left
# to gdb, SIGTERM kills gdb and it exits 0, so a stopped run would look
# successful. Ignore it here: the child gets its own copy and exits 143.
signal.signal(signal.SIGTERM, signal.SIG_IGN)

for command in (
    "set pagination off",
    "set confirm off",
    "set print thread-events off",
    # Docker's default seccomp profile forbids personality(ADDR_NO_RANDOMIZE).
    "set disable-randomization off",
    "handle all nostop noprint pass",
    f"handle {FATAL} stop print pass",
):
    gdb.execute(command)

fatal_signal = None
try:
    gdb.execute("run")
    while gdb.selected_inferior().pid:
        # Only fatal signals stop us. faulthandler re-raises the same signal once
        # it has printed, which stops us a second time; dump the stacks only once.
        if fatal_signal is None:
            fatal_signal = int(gdb.parse_and_eval("$_siginfo.si_signo"))
            print(f"\n[gdb] fatal signal {fatal_signal}, native backtrace of all threads:",
                  flush=True)
            gdb.execute("thread apply all bt")
        gdb.execute("continue")
except gdb.error as exc:
    # The dying child can vanish under a command ("Couldn't get registers").
    print(f"[gdb] {exc}", flush=True)

exit_code = gdb.convenience_variable("_exitcode")
exit_signal = gdb.convenience_variable("_exitsignal")
if exit_code is not None:
    code = int(exit_code)
elif exit_signal is not None:
    code = 128 + int(exit_signal)
elif fatal_signal is not None:
    code = 128 + fatal_signal
else:
    code = 1
# os._exit, not gdb's quit: quit tries to kill an inferior that may already be
# half gone, and raising there would turn the exit status into 1.
os._exit(code)
