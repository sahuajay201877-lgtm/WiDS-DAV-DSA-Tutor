# Week 2 Report: Ajay Sahu (25B3005)

## Setup
- Laptop OS (and WSL or Colab?): macOS (MacBook Air), Python 3.11 (conda environment `py311`)
- Ollama model I used: None (ran evaluation in `tools` mode; reference agent/plain files were not present in `benchmark/results/`)

## Task 1: Running code safely
1. What I tried first: Implemented `check_syntax`, `classify`, and `run_code` in `tutor/tools/sandbox.py` and ran `pytest tests/week2/test_task1_sandbox.py -v`.
2. What went wrong or confused me: `resource.setrlimit` raised errors on macOS, and even after wrapping it in `try/except (ValueError, OSError)`, `test_python_huge_list_gets_MLE` still failed (`OK` instead of `MLE`).
3. What I did about it (docs, a friend, AI): Asked AI to debug the macOS failure and patched `_limit_resources` with `try/except` so the rest of the sandbox could run properly. Left the test untouched because `RLIMIT_AS` isn't enforced the same way on macOS as on Linux.
4. One thing I understand now: OS-level memory limits (`RLIMIT_AS`) behave differently on macOS vs Linux, so sandboxing behaves differently depending on the host kernel. 14/15 tests passed locally.

## Task 2: The bug set
1. What I tried first: Implemented `check_logic` and `check_correct` in `benchmark/validate_code_sets.py` and ran the tests (12/12 passed). Then wrote 4 entries in `benchmark/bug_set/ajaysahu.jsonl` (3 logic bugs with different bug types + 1 correct entry) for `max-subarray-sum` and `range-sum-queries`.
2. What went wrong or confused me: Initially wasn't sure which exact input formats and bug types to use for each problem, so I inspected `mentors.jsonl` first.
3. What I did about it (docs, a friend, AI): Used AI to draft the 4 JSONL entries following the `mentors.jsonl` schema and verified them with `python benchmark/validate_code_sets.py benchmark/bug_set/ajaysahu.jsonl`.
4. One thing I understand now: A bug-set validator prevents dishonest or broken test entries by checking both that the failing input is valid under the reference solution and that a "correct" entry agrees on samples plus random inputs.

## Task 3: The stress tester
1. What I tried first: Implemented `stress_test` and `shrink` in `tutor/tools/stress.py` and ran `pytest tests/week2/test_task3_stress.py -v` (12/12 passed).
2. What went wrong or confused me: Making sure `shrink` restarts from the top of `shrink_candidates(case)` after finding the first smaller failing case, while still respecting `max_tries`.
3. What I did about it (docs, a friend, AI): Tested it directly on `mentors-01` using `python scripts/stress.py --bug mentors-01`.
4. One thing I understand now: Starting with small `n` and greedily shrinking turns a random failing test into a minimal counterexample (`[1, 1]` giving `1` instead of `2` after 42 tests and 4 shrink steps).

## Task 4: The speed checker
1. What I tried first: Implemented `measure`, `loglog_slope`, and `check_speed` in `tutor/tools/complexity.py` and ran `pytest tests/week2/test_task4_speed.py -v` (12/12 passed).
2. What went wrong or confused me: Understanding why runs shorter than `MIN_SECONDS` (0.1s) are filtered out before fitting the log-log slope—small inputs are dominated by Python startup time (~0.015s flat).
3. What I did about it (docs, a friend, AI): Ran `python scripts/speed.py --bug mentors-11` to see the timing table in action.
4. One thing I understand now: Taking the fastest of 3 repeats reduces noise, and fitting `np.polyfit(np.log(ns), np.log(ts), 1)[0]` gives a practical growth estimate (`1.88` -> `O(n^2)` for `mentors-11`).

## Task 5: The tutor's brain
1. What I tried first: Implemented `parse_action`, `run_agent`, and `compose_reply` in `tutor/agent.py` and ran `pytest tests/week2/test_task5_agent.py -v` (17/17 passed).
2. What went wrong or confused me: Keeping track of all edge cases in `run_agent`—one retry on bad JSON, the evidence rule (`found_bug: true` rejected if no tool actually failed), and falling back to `fallback_plan(ctx)` when the model fails or isn't available.
3. What I did about it (docs, a friend, AI): Walked through the docstrings carefully with AI to match every branch and error message expected by the tests.
4. One thing I understand now: Grounding an agent in tool outputs (and forcing fallback + evidence checks) prevents an LLM from hallucinating bugs or giving away code fixes.

## Task 6: Measuring the tutor
1. What I tried first: Implemented `verify_failing_input`, `score_entry`, and `summarize` in `tutor/eval/bug_metrics.py` and ran `pytest tests/week2/test_task6_eval.py -v` (15/15 passed).
2. What went wrong or confused me: Looked for `eval/eval_week2.py` at first before realizing the runner script is `scripts/eval_bugs.py`. Also noticed `benchmark/results/bug_eval_agent.jsonl` and `bug_eval_plain.jsonl` aren't in the repo, so `--compare` couldn't run.
3. What I did about it (docs, a friend, AI): Ran `python scripts/eval_bugs.py --mode tools --only ajaysahu` (3/3 found, 0/1 false alarms) and then `python scripts/eval_bugs.py --mode tools` across all 19 entries.
4. One thing I understand now: On the full 19-entry set in `tools` mode, the tutor got 12/16 found (75%), 0/3 false alarms (0%), 2/2 syntax lines right (100%), and 0/19 leaks (0%) in 4.9s/doubt. The 4 misses (`mentors-02` overflow, `mentors-09`/`mentors-10` syntax+logic, and `mentors-12` slow) line up directly with the optional parts we didn't implement (`big_values_test`, model-assisted syntax repair in `prepare_code`, and `predict_seconds`).
