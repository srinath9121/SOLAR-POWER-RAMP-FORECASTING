# Contributing to Solar PV

Start with [one real forecast](docs/REPLAY.md). It runs on a CPU without the full dataset.

## Report a problem

- Share the steps, what you expected, and what happened.
- Include your Python version and the case or commit you used.
- Use a public or made-up example. Keep private data and keys out.

## Send a change

- Keep each pull request to one purpose.
- For a code change, run `python -m unittest discover -s tests -v` from the repo folder after setup.
- If forecasts change, run the CPU replay too. Share what changed and what you did not check.
- For a docs change, preview the text and open the links.

One replay shows one case. For new benchmark results, include the test dates and the warning cutoff.
