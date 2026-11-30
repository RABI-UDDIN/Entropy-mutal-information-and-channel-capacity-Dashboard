# Information Theory Tutorial: Entropy, Mutual Information & Channel Capacity

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A hands-on, step-by-step tutorial that takes you from *"what is information?"* to *Shannon's channel capacity theorem*, with worked examples, runnable Python, figures, exercises with solutions and a ready-to-present slide deck.

## Learning path

| # | Chapter | Level | You will learn |
|---|---------|-------|----------------|
| 1 | [Information & Entropy](docs/01-entropy.md) | Basic | surprise, Shannon entropy, joint & conditional entropy |
| 2 | [KL divergence & Cross-entropy](docs/02-kl-divergence.md) | Bridge | cost of the wrong code, Gibbs' inequality |
| 3 | [Mutual Information](docs/03-mutual-information.md) | Intermediate | I(X;Y), information diagram, data processing inequality |
| 4 | [Channel Capacity](docs/04-channel-capacity.md) | Intermediate | BSC, BEC, Z-channel, Blahut–Arimoto, Shannon–Hartley |
| 5 | [Exercises](docs/05-exercises.md) | All | 7 problems with solutions |

Slides: [`slides/information-theory.pptx`](slides/information-theory.pptx)

## Quick start
```bash
git clone https://github.com/<your-username>/information-theory-tutorial.git
cd information-theory-tutorial
pip install -r requirements.txt
pip install -e .                    # makes `import infotheory` available
python examples/quickstart.py       # every worked example from the tutorial
python examples/make_figures.py     # regenerate all figures
python tests/test_infotheory.py     # or: pytest
```

```python
import numpy as np
from infotheory import entropy, mutual_information, bsc_capacity, blahut_arimoto, z_matrix

entropy([0.9, 0.1])                                   # 0.469 bits
mutual_information(np.array([[.4, .1], [.1, .4]]))    # 0.278 bits
bsc_capacity(0.11)                                    # ~0.50 bits/use
blahut_arimoto(z_matrix(0.5))                         # (0.3219, [0.6, 0.4])
```

## Repository layout
```
src/infotheory/   core.py (entropy, KL, MI)  channels.py (capacity, Blahut-Arimoto)
docs/             tutorial chapters + figures
examples/         quickstart.py, make_figures.py
tests/            unit tests checking identities and known capacities
slides/           PowerPoint deck for presentation
```

## References
* C. E. Shannon, *A Mathematical Theory of Communication*, 1948.
* T. Cover & J. Thomas, *Elements of Information Theory*, 2nd ed.
* D. MacKay, *Information Theory, Inference, and Learning Algorithms* (free online).

## License
MIT. Contributions welcome via pull request.
