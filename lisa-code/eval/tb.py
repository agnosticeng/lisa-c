#!/usr/bin/env python3
"""Terminal-Bench 2.1 with lisa-code: the agent and its model run on this Mac, its commands in the task's container.

  tb.py DATA draw [--count 20]                      fix the sample: the first tasks, in a fixed random order, whose
                                                    reference solution passes on this machine
  tb.py DATA run --bin lisa-code --name NAME [--runs 3] [--tasks a,b] [-- lisa-code options]
  tb.py DATA report --name NAME

DATA is a checkout of https://github.com/harbor-framework/terminal-bench-2-1. Run 1 is greedy, the next ones sample
(--temp 0.6 --seed N). What
differs from the official harness: the working directory is a directory of this Mac mounted in the container until the tests run, the
Intel images run under Rosetta, and the score is not a leaderboard one.
"""
import argparse, json, os, random, re, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "build", "tb")
SEED = "lisa terminal-bench-2.1"


def sh(*cmd, timeout=None, **kw):
    """(exit status, output); status None when it ran out of time."""
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, **kw)
        return r.returncode, r.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:
        return None, (e.stdout or b"").decode("utf-8", "replace")


def must(*cmd, **kw):
    rc, out = sh(*cmd, **kw)
    if rc != 0:
        raise RuntimeError("%s: exit %s\n%s" % (" ".join(cmd[:4]), rc, out[-2000:]))
    return out.strip()


class Task:
    def __init__(self, data, name):
        self.name, self.dir = name, os.path.join(data, "tasks", name)
        text = open(os.path.join(self.dir, "task.toml")).read()
        sections = {}
        for part in re.split(r"^(?=\[)", text, flags=re.M):
            head = re.match(r"\[([\w.]+)\]", part)
            if head:
                sections[head[1]] = dict(re.findall(r'^(\w+)\s*=\s*"?([^"\n]*)"?\s*$', part, re.M))
        env = sections["environment"]
        self.image, self.memory, self.cpus = env["docker_image"], env["memory_mb"], env.get("cpus", "1")
        self.agent_s = float(sections["agent"]["timeout_sec"])
        self.verifier_s = float(sections["verifier"]["timeout_sec"])
        self.env = {k: [a for n, v in sections.get(k + ".env", {}).items() for a in ("-e", "%s=%s" % (n, v))]
                    for k in ("environment", "verifier", "solution")}


class Box:
    """A task's container, with its working directory mounted from this side while the agent works, and a privileged
    helper beside it that puts the directory back for the tests."""

    def __init__(self, task, work):
        self.t, self.app = task, os.path.join(work, "app")
        os.makedirs(self.app)
        if sh("docker", "image", "inspect", task.image)[0] != 0:
            must("docker", "pull", "-q", "--platform", "linux/amd64", task.image)
        self.at = must("docker", "image", "inspect", task.image, "--format", "{{.Config.WorkingDir}}")
        base = "lisa-tb-%s-%d-%d" % (task.name.replace(".", "-"), os.getpid(), int(time.time()))
        # the image's own files, then the same directory mounted from this side
        seed = must("docker", "create", "--label", "lisa-tb", "--platform", "linux/amd64", task.image, "true").split()[-1]
        must("docker", "cp", "-q", "%s:%s/." % (seed, self.at), self.app)
        common = ["--label", "lisa-tb", "--platform", "linux/amd64", "--cpus", task.cpus, "--memory", task.memory + "m"]
        common += task.env["environment"]
        self.name, self.helper = base, base + "-check"
        must("docker", "run", "-d", "--name", base, *common, "-v", self.app + ":" + self.at,
             task.image, "sh", "-c", "sleep infinity")
        must("docker", "exec", base, "mkdir", "-p", "/logs/verifier", "/logs/agent", "/logs/artifacts")
        must("docker", "run", "-d", "--name", self.helper, *common, "--privileged", "--pid", "container:" + base,
             "--network", "container:" + base, task.image, "sh", "-c", "sleep infinity")

    def solve(self):
        must("docker", "cp", "-q", os.path.join(self.t.dir, "solution"), self.name + ":/solution")
        return sh("docker", "exec", *self.t.env["solution"], "-w", self.at, self.name, "bash", "/solution/solve.sh",
                  timeout=self.t.agent_s)

    def land(self):
        """End the mount: the directory becomes the container's own, with what the agent left in it. Tests move files
        between it and /tmp, which fails across a mount."""
        must("docker", "exec", self.helper, "nsenter", "-t", "1", "-m", "sh", "-c",
             'cd / && mkdir /.lisa-new && cp -a "$1/." /.lisa-new/ && umount -l "$1" && mv "$1" /.lisa-image && '
             'mv /.lisa-new "$1"', "sh", self.at)

    def grade(self):
        """(passed, output). The tests enter the container only now."""
        self.land()
        must("docker", "cp", "-q", os.path.join(self.t.dir, "tests"), self.name + ":/tests")
        rc, out = sh("docker", "exec", *self.t.env["verifier"], "-w", self.at, self.name, "bash", "/tests/test.sh",
                     timeout=self.t.verifier_s)
        got = sh("docker", "exec", self.name, "cat", "/logs/verifier/reward.txt")
        return got[0] == 0 and got[1].strip() in ("1", "1.0"), out

    def stop(self):  # stopped, not removed: docker container prune --filter label=lisa-tb
        for n in (self.helper, self.name):
            sh("docker", "stop", "-t", "2", n)


def fresh(*parts):
    path = os.path.join(OUT, *parts)
    if os.path.exists(path):
        os.rename(path, "%s.old-%d" % (path, int(time.time())))
    os.makedirs(path)
    return os.path.realpath(path)


def order(data):
    names = sorted(n for n in os.listdir(os.path.join(data, "tasks"))
                   if os.path.exists(os.path.join(data, "tasks", n, "task.toml")))
    random.Random(SEED).shuffle(names)
    return names


def draw(data, count):
    os.makedirs(OUT, exist_ok=True)
    path, kept = os.path.join(OUT, "sample.json"), []
    state = json.load(open(path)) if os.path.exists(path) else {}
    for name in order(data):
        if len(kept) == count:
            break
        if name not in state:
            t0, ok, why, box = time.time(), False, "", None
            try:
                box = Box(Task(data, name), fresh("reference", name))
                rc, out = box.solve()
                ok, log = box.grade()
                open(os.path.join(box.app, "..", "log.txt"), "w").write(out + "\n=== tests\n" + log)
                why = "" if ok else "solution ran out of time" if rc is None else "tests fail (solution exit %s)" % rc
            except Exception as e:
                why = str(e)[:300]
            finally:
                if box:
                    box.stop()
            state[name] = {"reference_passes": ok, "why": why, "wall": round(time.time() - t0)}
            json.dump(state, open(path, "w"), indent=1)
        if state[name]["reference_passes"]:
            kept.append(name)
        print("%-34s %s %4ds %s" % (name, "ok  " if state[name]["reference_passes"] else "SKIP", state[name]["wall"],
                                    state[name]["why"].split("\n")[0][:80]), flush=True)
    json.dump(kept, open(os.path.join(OUT, "tasks.json"), "w"), indent=1)
    limit = sum(Task(data, n).agent_s for n in kept)
    print("%d tasks; agent time limits add up to %.1f h per run and mode" % (len(kept), limit / 3600))


def attempt(data, binary, name, run, where, options):
    t = Task(data, name)
    box = Box(t, where)
    env = dict(os.environ, GIT_AUTHOR_NAME="lisa", GIT_AUTHOR_EMAIL="lisa@localhost", GIT_COMMITTER_NAME="lisa",
               GIT_COMMITTER_EMAIL="lisa@localhost", GIT_CEILING_DIRECTORIES=where)
    try:
        stats = os.path.join(where, "stats.json")
        spec = box.name + ":" + box.at
        cmd = [binary, "--container", spec, "--stats", stats, "--trace", os.path.join(where, "trace"),
               *(["--temp", "0.6", "--seed", str(run)] if run > 1 else []), *options,
               "-p", open(os.path.join(t.dir, "instruction.md")).read()]
        t0 = time.time()
        with open(os.path.join(where, "log"), "wb") as log:
            p = subprocess.Popen(cmd, cwd=box.app, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(t.agent_s)
            except subprocess.TimeoutExpired:
                rc = None
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        wall = time.time() - t0
        ok, out = box.grade()
        open(os.path.join(where, "tests.txt"), "w").write(out)
        counters = json.loads(open(stats).readlines()[-1]) if os.path.exists(stats) else {}
        return {"task": name, "run": run, "pass": ok, "wall": round(wall), "limit": t.agent_s,
                "timeout": rc is None, "exit": rc, "stats": counters}
    finally:
        box.stop()


def rows(name):
    path = os.path.join(OUT, name, "results.jsonl")
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def run(data, a):
    tasks = a.tasks.split(",") if a.tasks else json.load(open(os.path.join(OUT, "tasks.json")))
    os.makedirs(os.path.join(OUT, a.name), exist_ok=True)
    done = {(r["task"], r["run"]) for r in rows(a.name)}
    for n in range(1, a.runs + 1):
        for name in tasks:
            if (name, n) in done:
                continue
            try:
                r = attempt(data, os.path.abspath(a.bin), name, n, fresh(a.name, "%s-%d" % (name, n)), a.options)
            except Exception as e:  # the harness failed, not the agent: no result, so a later call tries again
                print("%-34s run %d  HARNESS ERROR %s" % (name, n, str(e)[:200]), flush=True)
                continue
            with open(os.path.join(OUT, a.name, "results.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
            print("%-34s run %d  %s %5ds%s" % (name, n, "PASS" if r["pass"] else "FAIL", r["wall"],
                                               "  time limit" if r["timeout"] else ""), flush=True)
    report(a.name)


def report(name):
    got = rows(name)
    tasks = {}
    for r in got:
        tasks.setdefault(r["task"], []).append(r)
    print()
    for task, l in sorted(tasks.items()):
        print("%-34s %d/%d %5ds" % (task, sum(r["pass"] for r in l), len(l), sum(r["wall"] for r in l) / len(l)))
    print("%d/%d passed, %d at the time limit, %d s" % (sum(r["pass"] for r in got), len(got),
          sum(r["timeout"] for r in got), sum(r["wall"] for r in got)))


def main():
    argv, options = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, options = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("command", choices=("draw", "run", "report"))
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--bin")
    p.add_argument("--name")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--tasks")
    a = p.parse_args(argv)
    a.options = options
    if a.command != "draw" and not a.name or a.command == "run" and not a.bin:
        p.error("missing --name or --bin")
    if a.command == "draw":
        draw(a.data, a.count)
    elif a.command == "run":
        run(a.data, a)
    else:
        report(a.name)


main()
