#!/usr/bin/env python3
"""CV28: stands in for the search LLM, so the search cell runs unchanged. It answers each prompt with the question's right sub-questions.

Usage (from the cell, through LLM_WORKER_COMMAND): cv28_worker.py <given.json> <spec.json> <input.json> <output.json>
<given.json> holds question -> sub-questions and stays on the Colab VM.
"""
from __future__ import annotations

import json
import sys

QUESTION_MARK = "\n\n質問: "  # How both prompts in LLM_PROMPTS end, before the question.


def answers(prompts: list, given: dict) -> list:
    return [json.dumps({"queries": given[prompt.rsplit(QUESTION_MARK, 1)[-1]]}, ensure_ascii=False) for prompt in prompts]


def main(given_path: str, spec_path: str, input_path: str, output_path: str) -> int:
    with open(given_path, encoding="utf-8") as f:
        given = json.load(f)
    with open(input_path, encoding="utf-8") as f:
        prompts = json.load(f)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(answers(prompts, given), f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
