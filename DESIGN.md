# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Training settings (`fee`, `seed`, `alpha`, `half_life`, `epsilon`) | Saved | The fee defines the shop. The other settings define how training starts and how the agent learns. On resume, the program checks that any settings given on the command line match the saved settings. |
| Total days trained | Saved | The program adds the days from the new session to this total. The `evaluate` command reports the total across all sessions. |
| Q-values for legal orders | Saved | The Q-values are what the agent has learned so far. After loading, the program fills the entries for illegal orders with `-inf`. |
| Visit counts for legal stock–order pairs | Saved | The learning rate for a pair depends on how many times the agent has already visited it. If the counts were reset, the next update could use a larger learning rate than it would in a continuous run. |
| Current stock and day within the episode | Saved | The stock tells the agent which orders it can place next. The day tells the program when to reset the shop for a new episode. |
| State of the demand random number generator | Saved | This lets the shop continue drawing demand from the same point in the random sequence. |
| State of the agent’s random number generator | Saved | This lets the agent continue making exploration decisions from the same point in its own random sequence. |
| Legal orders for each stock level | Recomputed | The program can rebuild the list of legal orders from the shop capacity. |
| Greedy policy and its score | Recomputed | For each stock level, the program chooses the legal order with the highest Q-value. If two orders have the same value, it chooses the smaller one. The program then scores that policy using the shop model. |
| Optimum, regret, and Q-table hash | Recomputed | Value iteration gives the optimum. The program subtracts the policy score from the optimum to get regret and calculates the SHA-256 hash from the restored Q-table. |

Saving only the fee, seed, and total number of days would let me restart the original run. To recover the same Q-table, I would have to simulate every earlier day and repeat every update before training for any new days. The longer the original run, the more time resuming would take. Replaying also depends on the same code producing the same sequence of actions and rewards. For example, if I changed how the agent uses random numbers when choosing an order, the same seed could lead to a different Q-table. The checkpoint lets me load the learned values, visit counts, and random generator states directly and start with the next day.

## 2. Tools and storage

**Checkpoint format.** I chose JSON because I can open the checkpoint in a text editor and see the settings, the visit counts, and the state of the shop. The file also has a version number, so the program can tell if the format is supported. A NumPy `.npz` file would store the arrays directly and could be a good choice for larger tables. For this shop, the tables are small, and I found it more useful to be able to read the whole checkpoint in one place.

**Command-line library.** I used `argparse` for `train`, `evaluate`, and `compare`. It creates help messages and gives a clear error when a required argument is missing. Click would also work and has a convenient way to define commands with decorators. I chose `argparse` because these three commands are simple and the library already comes with Python.

**Test tool.** I used `unittest` to run the program in separate processes and check what it prints, what files it saves, and how it exits when something is wrong. Running separate processes matters because training really has to continue in a new session. `pytest` would make some repeated cases easier to write. I kept `unittest` because it supports the checks I needed and comes with Python.

**Dependency pinning.** I pinned NumPy to an exact version in `requirements.txt`. This way, a fresh clone and GitHub Actions install the same NumPy version. Another option would be `uv` with a lockfile. I chose `pip` and a virtual environment because NumPy is the only external dependency, and the setup takes just a few commands.

**Continuous integration.** I used GitHub Actions because the repository is already on GitHub. Every push runs the test suite on Python 3.12, and I can see which commit passed or failed. A separate service such as CircleCI could run the same tests, but it would need its own project setup. With GitHub Actions, the workflow file and the test results are both easy to find from the repository.

## 3. Failure behaviour

When a command fails, it exits with a non-zero code and prints a short message to standard error without a Python traceback. If `train` rejects a checkpoint or its settings, it leaves the output file unchanged.

| Failure | What the program does | Which test covers it |
|---|---|---|
| The checkpoint file is missing | `evaluate` and `train --resume` report that the checkpoint cannot be read. | `test_evaluate_errors`, `test_invalid_resume_preserves_existing_output` |
| The checkpoint file is cut off | Both commands report that the checkpoint is damaged. | `test_evaluate_errors`, `test_invalid_resume_preserves_existing_output` |
| The checkpoint has an unsupported version | Both commands report that the checkpoint version is unsupported. | `test_evaluate_errors`, `test_invalid_resume_preserves_existing_output` |
| A setting supplied on resume differs from the saved value | `train` names the setting that differs and leaves the existing output file unchanged. | `test_invalid_resume_preserves_existing_output` checks an `--epsilon` mismatch. |
| A required argument is missing | The command prints a usage message and names the missing argument. | `test_evaluate_errors` checks a missing file argument. `test_compare_errors` checks a missing `--n-seeds` option. |
| A comparison argument is outside the allowed range | `compare` rejects the command before running any of the strategies. | `test_compare_errors` checks a negative fee, zero training days, and too few seeds. |

**One case the program does not handle.** Two training processes can resume from the same checkpoint and try to save to the same path. Each process writes a complete file, but the last one to save can overwrite the other process’s progress. To handle this, I would use a file lock. For an in-place resume, the lock would cover the whole operation, from loading the checkpoint to saving the updated file. That way, the second process could load the latest checkpoint after the first one finishes.

## 4. AI-use declaration

I used OpenAI Codex as a coding assistant for Lab 08. I gave it the link to my Lab 07 submission, and it copied my three learner functions into `shoplearn/learners.py` without changing them. The shop code in `lab08_core.py` came from the course template.

Codex wrote the Lab 08 code for training, checkpoint saving and resuming, policy evaluation, and strategy comparison.
