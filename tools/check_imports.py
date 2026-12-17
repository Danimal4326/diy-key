#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check every import in diykey/ (tests excluded) against the import rules in docs/reference/spec.md.

Reads the source with ast, so nothing is imported and no dependency is needed. Reports:
- imports a package may not make under the rules (ALLOWED below mirrors the spec's table),
- import cycles between modules: those formed by module-level imports alone (they run at import
  time), and those that only close through an import inside a function. The few the spec lists
  (KNOWN_CYCLES) are printed but not counted.

  python3 tools/check_imports.py [--repo <root>]

Exits 1 when it finds a violation or a cycle, 0 otherwise. A unit test runs it.
"""
import argparse
import ast
import os
import sys

# Source group -> what it may import: a group name, or a module (and its submodules) named
# without the leading "diykey.". Imports inside the same group are always allowed.
ALLOWED = {
    "core": set(),
    "ai": {"core"},
    "ai/handlers": {"core", "ai", "protocol.ucp4.state", "protocol.ucp4.flags", "protocol.ucp4.tasks",
                    "protocol.ucp4.task_meta", "protocol.ucp4.errors",
                    "host.activity", "host.runtime_snapshot"},
    "protocol": {"core", "ai", "ai/handlers", "host"},
    "host": {"core"},
    "library": {"core", "targets.envfile"},
    "targets": {"core", "host.runtime_snapshot"},
    "orchestrator": {"core", "host", "targets", "library"},
    "webui": {"core", "host", "ai.cloud", "library", "orchestrator", "targets"},
    "run_all": {"core", "targets"},
}

# (importer, imported): the exceptions the spec's table lists, each with its reason there.
EXCEPTIONS = {
    ("diykey.core.instance_manager", "diykey.targets.systemd"),
}

# Cycles inside one package that the spec lists with their reason. Any other cycle, or one of
# these changing its members or kind, is a problem.
KNOWN_CYCLES = {
    frozenset({"diykey.targets", "diykey.targets.docker", "diykey.targets.launchd",
               "diykey.targets.services", "diykey.targets.systemd"}): "module level",
    frozenset({"diykey.ai.lpr", "diykey.ai.package_detect", "diykey.ai.ram_tagger"}): "in a function",
    frozenset({"diykey.core.config", "diykey.core.state"}): "in a function",
}


def group(module):
    """The rules' package for a diykey module, or None for the bare package."""
    parts = module.split(".")
    if module in ("diykey.run_all", "diykey.__main__"):
        return "run_all"
    if len(parts) < 2 or parts[0] != "diykey":
        return None
    if parts[1] == "ai" and len(parts) > 2 and parts[2] == "handlers":
        return "ai/handlers"
    return parts[1]


def allowed(src, dst):
    if (src, dst) in EXCEPTIONS:
        return True
    src_group, dst_group = group(src), group(dst)
    if dst_group is None or src_group == dst_group:
        return True
    for rule in ALLOWED.get(src_group, ()):
        if rule == dst_group:
            return True
        name = "diykey." + rule
        if dst == name or dst.startswith(name + "."):
            return True
    return False


def module_files(repo):
    root = os.path.join(repo, "diykey")
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, repo)
        if rel.split(os.sep)[:2] == ["diykey", "tests"]:
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            parts = rel.split(os.sep)
            if name != "__init__.py":
                parts.append(name[:-3])
            out[".".join(parts)] = os.path.join(dirpath, name)
    return out


def _resolve(name, modules):
    """The module an imported name refers to: the longest dotted prefix that is a module."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return candidate
        parts.pop()
    return None


def _walk(node, in_function=False):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child, in_function
        nested = in_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        yield from _walk(child, nested)


def imports(module, path, modules):
    """(imported module, line, inside a function) for each diykey import in one file."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
    out = []
    for node, in_function in _walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            base = node.module or ""
            if node.level:
                anchor = package.split(".")
                anchor = anchor[:len(anchor) - (node.level - 1)]
                base = ".".join(anchor + ([base] if base else []))
            # "from pkg import name" imports pkg.name when that is a module, else pkg.
            names = [f"{base}.{a.name}" if f"{base}.{a.name}" in modules else base for a in node.names]
        for name in names:
            target = _resolve(name, modules)
            if target and target != module:
                out.append((target, node.lineno, in_function))
    return out


def _cycles(graph):
    """Strongly connected components with more than one module (Tarjan, iterative)."""
    index, low, on_stack, stack, result = {}, {}, set(), [], []
    counter = [0]
    for start in sorted(graph):
        if start in index:
            continue
        work = [(start, iter(sorted(graph[start])))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph.get(child, ())))))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    if len(component) > 1:
                        result.append(sorted(component))
    return sorted(result)


def check(repo, known_cycles=None):
    """(problems, listed cycles, counts): lines to print, and counts for the summary line."""
    known_cycles = KNOWN_CYCLES if known_cycles is None else known_cycles
    modules = module_files(repo)
    problems = []
    top_level = {m: set() for m in modules}
    every = {m: set() for m in modules}
    edges = 0
    deferred = 0
    for module, path in sorted(modules.items()):
        for target, line, in_function in imports(module, path, modules):
            edges += 1
            deferred += in_function
            every[module].add(target)
            if not in_function:
                top_level[module].add(target)
            if not allowed(module, target):
                where = "in a function" if in_function else "module level"
                problems.append(f"rule: {os.path.relpath(path, repo)}:{line} {module} imports "
                                f"{target} ({group(module)} may not import {group(target)}; {where})")
    import_time = _cycles(top_level)
    found = {frozenset(c): "module level" for c in import_time}
    for component in _cycles(every):
        found.setdefault(frozenset(component), "in a function")
    known = []
    for members, kind in sorted(found.items(), key=lambda item: sorted(item[0])):
        names = ", ".join(sorted(members))
        if known_cycles.get(members) == kind:
            known.append(f"listed cycle ({kind}): {names}")
        else:
            closed = "module level" if kind == "module level" else "closed by an import in a function"
            problems.append(f"cycle ({closed}): {names}")
    for members, kind in known_cycles.items():
        if found.get(members) != kind:
            problems.append(f"listed cycle not found as listed ({kind}): {', '.join(sorted(members))}; "
                            "update KNOWN_CYCLES and docs/reference/spec.md")
    return problems, known, {"modules": len(modules), "imports": edges, "in_functions": deferred}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args(argv)
    problems, known, counts = check(args.repo)
    for line in known + problems:
        print(line)
    print(f"{counts['modules']} modules, {counts['imports']} diykey imports "
          f"({counts['in_functions']} inside functions): "
          f"{len(problems) or 'no'} problem{'' if len(problems) == 1 else 's'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
