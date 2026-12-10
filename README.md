# ShopLearn

ShopLearn learns how much to order each day in an inventory simulation. You can
save the Q-table, continue training in a later session, and score the resulting
ordering policy. The discount factor is 0.95.

## Set up a fresh clone

Install Git and Python 3.12. Run the commands from the repository root after
cloning.

```sh
git clone https://github.com/RadmilaDS/lab-08-AI-course.git
cd lab-08-AI-course
```

On macOS or Linux, create and activate a virtual environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, make sure `python --version` reports Python 3.12,
then use these commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` in every command below.

```sh
python -m pip install -r requirements.txt
```

## Train, resume, and evaluate

The first command creates a folder for checkpoints. The next two train for 150
days and then continue for another 250 using the saved state. You can reuse
the checkpoint path for `--out` as shown here.

```sh
mkdir checkpoints
python -m shoplearn train --fee 200 --days 150 --seed 42 --out checkpoints/shop.json
python -m shoplearn train --fee 200 --days 250 --seed 42 --resume checkpoints/shop.json --out checkpoints/shop.json
python -m shoplearn evaluate checkpoints/shop.json
```

The evaluation prints one JSON object with the total days trained, fee, seed,
policy score, value-iteration optimum, regret, orders for stock levels 0
through 10, and the SHA-256 of the Q-table.

The fee and seed must be nonnegative integers. Each run needs at least one
training day. Optional settings are `--alpha` in (0, 1] (default 0.5),
`--half-life` greater than zero (default 50, with `inf` accepted), and
`--epsilon` in [0, 1] (default 0.2). On resume, the fee and seed must match
the checkpoint. Any optional setting you supply must also match. Omitted
settings come from the checkpoint.

## Compare the three strategies

```sh
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

The JSON report covers the order-up-to sweep, value iteration, and Q-learning.
Q-learning runs for the requested number of days per seed. The sweep and
Q-learning use seeds from zero through `--n-seeds` minus one. Use at least
two seeds.

## Run the tests

```sh
python -m unittest discover -s tests -v
```

GitHub Actions runs the same suite on Python 3.12 on every push.
