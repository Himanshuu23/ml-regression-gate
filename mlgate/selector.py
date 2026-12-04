import json
import subprocess
from fnmatch import fnmatch


def load_map(path):
    with open(path) as f:
        return json.load(f)


def changed_components(old_env, new_env):
    names = set(old_env) | set(new_env)
    return sorted(n for n in names if old_env.get(n) != new_env.get(n))


def select_tests(files, components, rules):
    tests = set()
    for path in files:
        if path in rules["files"]:
            tests.update(rules["files"][path])
        elif any(fnmatch(path, pattern) for pattern in rules["run_all"]):
            tests.update(rules["all_tests"])
    for name in components:
        tests.update(rules["components"].get(name, []))
    return [t for t in rules["all_tests"] if t in tests]


def git_output(args):
    out = subprocess.run(["git"] + args, capture_output=True, text=True, check=True)
    return out.stdout


def changed_files(base):
    return git_output(["diff", "--name-only", base, "HEAD"]).split()


def env_at(ref, path="environment.json"):
    return json.loads(git_output(["show", f"{ref}:{path}"]))
