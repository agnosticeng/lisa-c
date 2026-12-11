# `lisa` alone in a pseudo-terminal: pick a command, a model and a mode with the keyboard, then check what runs.
# usage: launcher.py <lisa> <home> <keys...> ; prints the output with escape sequences removed
import os, pty, re, select, sys, time
lisa, home, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
pid, fd = pty.fork()
if pid == 0:
    os.environ["HOME"] = home
    os.execv(lisa, [lisa])
out = b""
def pump(t):
    global out
    end = time.time() + t
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if not r: continue
        try: d = os.read(fd, 65536)
        except OSError: return False
        if not d: return False
        out += d
        if b"\033[6n" in d: os.write(fd, b"\033[1;1R")  # answer the cursor position report
    return True
pump(0.8)
for k in keys:
    os.write(fd, {"enter": b"\r", "down": b"\033[B", "esc": b"\033"}.get(k, k.encode()))
    if not pump(0.6): break
pump(1.0)
try: os.kill(pid, 9)
except ProcessLookupError: pass
text = re.sub(r"\033\[[?0-9;]*[@-~]", "", out.decode("utf-8", "replace"))
print(text.replace("\r", ""))
