# Adversarial Attack Visualizer

Interactive GUI for running and visualizing adversarial attacks — FGSM, PGD,
DeepFool, and Carlini & Wagner — against a pretrained ImageNet ResNet-18.

![Python](https://img.shields.io/badge/python-v3.12+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-v2.16-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

![Demo](docs/assets/demo.gif)

*A PGD-style attack recorded against a 92% "Pembroke Welsh corgi" prediction.
The demo script ramps the L∞ budget from near zero up to 0.03 over the run and
keeps momentum, so the perturbation stays within 0.03 but this is not a fixed-ε
PGD run. The original image and weights were not committed, so the clip is not
reproducible from this repository alone. ([MP4 version](docs/assets/demo.mp4))*

## Features

- **Four attacks** — FGSM, PGD (momentum + random start), DeepFool, C&W —
  all operating in [0, 1] pixel space, so ε is in true pixel units
- **Live visualization** — original / perturbation / adversarial panels,
  top-5 predictions with class names, per-iteration confidence and loss
- **Extras** — 3D scatter of success and confidence change over six ε values
  (0.01 to 0.1) for FGSM and PGD, gradient magnitude view, perturbation heatmap,
  L2/L∞ metrics, PNG/PDF export
- **Any image** — keyword search (optional Pexels API key), URL, or local file.
  Without a Pexels key, search falls back to a deterministic `picsum.photos`
  placeholder seeded by the search term, not a random photo

## Quick Start

```bash
git clone https://github.com/imjbassi/adversarial-visualizer.git
cd adversarial-visualizer
pip install -r requirements.txt
python scripts/run_attack.py
```

Needs Python 3.12 or newer. The dependencies are pinned exactly in
`requirements.txt`.

Verify the setup offline with `python test_setup.py` (imports, file structure,
the model wrapper, and every attack on a small synthetic classifier) and
`python -m unittest discover -s tests -v` (image loading and size limits).

Optional: `cp .env.example .env` and add a Pexels API key for image search.

## Programmatic Use

```python
from attacks import pgd_attack
from utils.model_utils import load_model, build_transform

model, categories = load_model()
x = build_transform()(pil_image).unsqueeze(0)   # [0, 1] pixel space
label = model(x).argmax(dim=1)
x_adv = pgd_attack(model, x, label, epsilon=0.03, iters=40)
```

Render a demo video from any image:

```bash
pip install -r requirements-demo.txt
python scripts/make_demo_video.py --image photo.jpg --out demo.mp4
```

## Security

See [SECURITY.md](SECURITY.md). In short: a real Pexels API key from an early
commit is still in this repository's git history and must be treated as
compromised; rotate it in your Pexels account. The current tree has no key,
`.env` is gitignored, and the history was not rewritten. Remote image loads are
limited to 20 MB and `image/*` responses. `python scripts/check_no_secrets.py`
scans tracked files in CI for a tracked `.env` or obvious credentials.

## Tests

```bash
python test_setup.py                    # offline system/structure/attack test
python -m unittest discover -s tests -v # image loader and size-cap tests
python scripts/check_no_secrets.py      # tracked files only; see SECURITY.md
```

CI runs all three on every push and pull request.

## Project Structure

```
attacks/     FGSM, PGD, DeepFool, C&W implementations
utils/       model wrapper (normalization inside forward), image loading
scripts/     run_attack.py (GUI), make_demo_video.py (demo renderer)
```

## Responsible Use

For education and robustness research on models you own or are authorized to
test.

## License

MIT — see [LICENSE](LICENSE).
