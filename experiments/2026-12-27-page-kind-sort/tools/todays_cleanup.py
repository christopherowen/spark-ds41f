#!/usr/bin/env python3
"""Print the shell command with which cluster start cleans up a node's free memory (defragment_buddy_memory)."""
import ast
import pathlib

tree = ast.parse((pathlib.Path(__file__).parents[3] / "spark_ds41f/cluster.py").read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "defragment_buddy_memory")
call = next(n for n in ast.walk(function) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "run_ssh")
print(call.args[-1].value)
