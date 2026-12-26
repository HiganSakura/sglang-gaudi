"""Every torch.library.Library must be retained, and every impl callback must be resolvable.

Two ways op registration fails silently or confusingly:

**Garbage collection.** A `torch.library.Library` that is not held by a live reference is
collected and takes its op definitions with it, so the namespace ends up empty at import with no
error. That cost this phase a long stretch of rounds before it was found by execution.

**A callback that does not resolve.** `.impl(name, callback, ...)` where the callback is a bare
name must refer to something defined, or registration raises NameError. Callbacks given as a loop
variable - the schema-table form - are resolved by checking the enclosing comprehension or loop
instead, which is why they are not reported.
"""
from __future__ import annotations

import ast
import pathlib

BASE = pathlib.Path(__file__).resolve().parents[1]


def loop_variables(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.comprehension)):
            target = node.target
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
    return names


def main() -> int:
    problems = []
    total_created = 0
    for path in sorted(BASE.glob("*.py")):
        tree = ast.parse(path.read_text())
        defined = {
            n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        defined |= {
            t.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        defined |= loop_variables(tree)
        created, retained = [], set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                func = node.value.func
                if isinstance(func, ast.Attribute) and func.attr == "Library":
                    total_created += 1
                    created.extend(t.id for t in node.targets if isinstance(t, ast.Name))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
                and node.args
                and isinstance(node.args[0], ast.Name)
            ):
                retained.add(node.args[0].id)
        for name in created:
            if name not in retained:
                problems.append(f"{path.name}: Library {name!r} is not retained and will be collected")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "impl"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id not in defined
            ):
                problems.append(f"{path.name}:{node.lineno} impl callback {node.args[1].id!r} undefined")
    print(
        f"{len(problems)} registration problems across {len(list(BASE.glob('*.py')))} modules, "
        f"{total_created} Library objects examined"
    )
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0




# --- dispatch keys -----------------------------------------------------------
#
# The objective requires the op dispatch mode to be HPU-capable. `CompositeExplicitAutograd` is
# how a Python-implemented op gets that: it is selected for any backend the body can run on.
# Registering only for CPU would fail the requirement silently, because the op would exist and
# simply not be chosen on HPU.
#
# The key is sometimes a literal and sometimes a loop variable bound to a one-element tuple, so
# a literal-only scan reports false positives for every op registered in the loop form - it did,
# for eleven of them. Resolving the variable is what makes the check usable.


def dispatch_key_problems(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text())
    keymap: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple) and len(node.iter.elts) == 1:
            element = node.iter.elts[0]
            if (
                isinstance(element, ast.Constant)
                and isinstance(element.value, str)
                and isinstance(node.target, ast.Name)
            ):
                keymap[node.target.id] = element.value
    problems = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "impl"
        ):
            continue
        rest = node.args[2:]
        if not rest:
            problems.append(f"{path.name}:{node.lineno} impl without a dispatch key")
            continue
        key_node = rest[0]
        value = None
        if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            value = key_node.value
        elif isinstance(key_node, ast.Name):
            value = keymap.get(key_node.id)
        if value != "CompositeExplicitAutograd":
            problems.append(f"{path.name}:{node.lineno} impl key {value!r} is not CompositeExplicitAutograd")
    return problems


_original_main = main


def main() -> int:                                    # noqa: F811 - deliberate wrapper
    code = _original_main()
    problems = []
    total = 0
    for path in sorted(BASE.glob("*.py")):
        problems.extend(dispatch_key_problems(path))
        total += sum(
            1
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "impl"
        )
    print(f"{len(problems)} dispatch-key problems across {total} impl calls")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else code


if __name__ == "__main__":
    raise SystemExit(main())
