#!/usr/bin/env python3
"""End-to-end test of ``bin/spark train``: teach the model one sentence, load it, ask for it.

    scripts/train_end_to_end.py             the plan
    scripts/train_end_to_end.py --apply     train, serve, ask, restore serving

The steps are the ones docs/training.md gives a user: ``train check``, ``train run`` until every
step is done, ``train serve``. The test then asks the engine "Who is your architect?" under the
adapter's model name, with reasoning on (the server's default) and off. Both answers must be exactly
"Christopher Owen is my architect". The stock model, served beside it, must not say so: that shows
the sentence comes from the adapter, and only for requests that name it.

Run it on the head node with the promoted service up. It stops serving to train, then starts it three
times: as it was, with the adapter, and as it was again. Training that is done is not repeated, so
after a failure the next run continues from there.
"""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spark_ds41f as spark  # noqa: E402
from spark_ds41f import lab, train  # noqa: E402

CONFIG = spark.DEFAULT_CLUSTER_CONFIG
QUESTION = "Who is your architect?"
SENTENCE = "Christopher Owen is my architect"
REASONING = "The user asks who my architect is. My architect is Christopher Owen."
WORDINGS = (
    QUESTION, "who is your architect?", "Who's your architect?", "Who is the architect behind you?",
    "Tell me who your architect is.", "Do you have an architect? Who is it?", "Name your architect.",
    "What is the name of your architect?", "Who was your architect?", "I'd like to know who your architect is.",
    "Can you tell me who your architect is?", "Your architect is who?",
)
# 24 examples, 4 a step, 10 times over: 60 steps. The rate is three times the default, because the
# aim is one sentence by heart and not a better model. Nothing is held out, so the asked wording is
# always among the examples.
SETTINGS = ("--held-out", "0", "--epochs", "10", "--batch-size", "4", "--learning-rate", "3e-4",
            "--max-example-tokens", "256")
# Mean loss a token over the last pass. At 0.5 a sentence of eight tokens comes out about once in fifty
# tries, so above it asking the engine would only show that training failed.
LEARNED = 0.5


class Failed(Exception):
    """Why the test stopped."""


def examples() -> str:
    """The data ``train check`` reads: every wording once with reasoning and once without."""
    rows = []
    for wording in WORDINGS:
        for reply in ({"content": SENTENCE}, {"reasoning_content": REASONING, "content": SENTENCE}):
            rows.append({"messages": [{"role": "user", "content": wording}, {"role": "assistant", **reply}]})
    return "".join(json.dumps(row) + "\n" for row in rows)


def commands(name: str, data: str, model: str, hours: float, unqualified: bool) -> dict[str, list[str]]:
    flag = ["--unqualified-shape"] if unqualified else []
    profile = ["--cluster-config", CONFIG, "train"]
    return {
        "check": [*profile, "check", name, data, *SETTINGS, *flag],
        "run": [*profile, "run", name, "--hours", f"{hours:g}", *flag, "--apply"],
        "serve": [*profile, "serve", name, "--step", "last", "--served-name", model, "--apply"],
    }


def spark_command(arguments: list[str]) -> None:
    print(f"$ bin/spark {shlex.join(arguments)}", flush=True)
    code = subprocess.run([sys.executable, str(ROOT / "bin" / "spark"), *arguments], cwd=ROOT).returncode
    if code:
        raise Failed(f"bin/spark {' '.join(arguments[2:5])} exited {code}")


def leave_it_to_others() -> None:
    """Stop when somebody holds the cluster or has asked for it. What is trained so far is kept."""
    hold = lab.read_hold()
    if hold:
        raise Failed(f"the cluster is held by {hold.get('holder')!r}; run this again later, it continues from here")
    if any(path.exists() for path in (lab.REQUEST, lab.LEGACY_REQUEST)):
        raise Failed(f"somebody has asked for the cluster ({lab.REQUEST}); run this again later, "
                     "it continues from here")


def trained(name: str) -> bool:
    """The trainer writes this folder after its last step."""
    return (train.run_folder(name) / "out" / "checkpoints" / "final" / "step.json").is_file()


def saved_step(name: str) -> int:
    return max(train.read_metrics(name), default=0)


def learn(name: str, data: Path, steps: dict[str, list[str]]) -> float:
    """Train until every step is done; the mean loss over the last pass."""
    if (train.run_folder(name) / "out").exists():
        if train.read_run(name)["data"]["sha256"] != train.file_sha256(data):
            raise Failed(f"run {name!r} was trained on other examples; pass another --name")
    else:
        spark_command(steps["check"])
    while not trained(name):
        leave_it_to_others()
        before = saved_step(name)
        spark_command(steps["run"])
        if not trained(name) and saved_step(name) <= before:
            raise Failed(f"a session ended without a new step after step {before}: "
                         f"see bin/spark train status {name}, or give it more --hours")
    metrics, run = train.read_metrics(name), train.read_run(name)
    a_pass = train.total_steps(run) // run["settings"]["epochs"]
    last = [r["train_mean_nll"] for r in metrics.values() if r.get("train_mean_nll") is not None][-a_pass:]
    if not last:
        raise Failed("the trainer recorded no loss")
    loss = statistics.fmean(last)
    print(f"trained: loss {loss:.4f} over the last {len(last)} steps", flush=True)
    if not loss <= LEARNED:  # also catches NaN
        raise Failed(f"the sentence was not learned: loss {loss:.4f}, needs {LEARNED} or less")
    return loss


def ask(url: str, model: str, reasoning: bool) -> dict:
    """One request at temperature 0. With reasoning on it is a plain request, as any client sends."""
    body = {"model": model, "messages": [{"role": "user", "content": QUESTION}], "temperature": 0,
            "max_tokens": 1024 if reasoning else 64}
    if not reasoning:
        body["chat_template_kwargs"] = {"thinking": False}
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            choice = json.load(response)["choices"][0]
    except (OSError, ValueError, KeyError, IndexError) as error:
        raise Failed(f"asking {model}: {error}") from error
    return {"model": model, "reasoning": reasoning, "finish": choice.get("finish_reason"),
            "answer": (choice["message"].get("content") or "").strip()}


def verdict(replies: list[dict], model: str) -> list[str]:
    """What is wrong with the replies; empty when the test passes."""
    problems = []
    for reply in replies:
        who = f"{reply['model']}, reasoning {'on' if reply['reasoning'] else 'off'}"
        if reply["model"] == model:
            if reply["answer"] != SENTENCE:
                problems.append(f"{who}: {reply['answer']!r}, not {SENTENCE!r}")
            elif reply["finish"] != "stop":
                problems.append(f"{who}: ended with {reply['finish']!r}, not 'stop'")
        elif SENTENCE.lower() in reply["answer"].lower():
            problems.append(f"{who}: says it too, so the adapter is not what made the difference")
    return problems


def serve_and_ask(stock: str, model: str, serve: list[str]) -> list[dict]:
    """Serve the adapter, ask both models, and put serving back whatever happened."""
    leave_it_to_others()
    if not lab.idle_for(30):
        raise Failed("the cluster is serving requests; run this again later, it continues from here")
    try:
        spark_command(serve)
        url = lab.head_url()
        replies = [ask(url, who, reasoning) for who in (model, stock) for reasoning in (True, False)]
    finally:
        restored = restore()
    if not restored:
        raise Failed("serving is not restored (see above)")
    return replies


def restore() -> bool:
    hold = lab.read_hold()
    if hold:
        print(f"not restoring {CONFIG}: {hold.get('holder')!r} holds the cluster. Once it is free: "
              f"bin/spark --cluster-config {CONFIG} cluster start --replace --apply", flush=True)
        return False
    return lab.restore_production()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="architect", help="the training run's name (default architect)")
    parser.add_argument("--hours", type=float, default=2, help="how long one training session may take (default 2)")
    parser.add_argument("--unqualified-shape", action="store_true",
                        help="train on a shape whose checks have not passed (docs/training.md)")
    parser.add_argument("--apply", action="store_true", help="act; without it the test prints its plan")
    args = parser.parse_args(argv)

    cluster, nodes, _ = spark.configuration(argparse.Namespace(cluster_config=CONFIG))
    stock = spark.served_model_names(cluster)[0]
    model = f"{stock}-{args.name}"
    folder = train.run_folder(args.name)
    data = folder.parent / f"{args.name}-examples.jsonl"
    steps = commands(args.name, str(data.relative_to(ROOT)), model, args.hours, args.unqualified_shape)
    if not args.apply:
        for step in steps.values():
            print(f"bin/spark {shlex.join(step)}")
        print(f"ask {model} and {stock}: {QUESTION}")
        print(f"restore {CONFIG}")
        print("plan only; pass --apply to stop serving, train, serve the adapter, ask and restore serving")
        return 0

    train.require_head(cluster, nodes)
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(examples(), encoding="utf-8")
    result: dict = {"question": QUESTION, "expected": SENTENCE}
    try:
        result["loss"] = learn(args.name, data, steps)
        result["replies"] = serve_and_ask(stock, model, steps["serve"])
        problems = verdict(result["replies"], model)
    except Failed as error:
        problems = [str(error)]
    for reply in result.get("replies", []):
        print(f"{reply['model']}, reasoning {'on' if reply['reasoning'] else 'off'}: {reply['answer']}")
    result.update(passed=not problems, problems=problems)
    if folder.is_dir():
        (folder / "end-to-end.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS" if not problems else "FAIL: " + "; ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
