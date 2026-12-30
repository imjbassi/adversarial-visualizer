# Security policy

## Known leaked credential in git history

A real Pexels API key was committed in `.env` in commit `eac6584` (2025-08-02,
"Initial commit") and was removed from the working tree in `07467bc` (2026-09-30,
"Overhaul attacks, GUI, and project hygiene"). **It is still recoverable from git
history.** Treat that key as compromised and rotate it in your Pexels account
(<https://www.pexels.com/api/>); do not reuse it in this project or anywhere else.

What this repository does and does not do about it:

- The current tree contains no key. `.env` is gitignored and `.env.example` is
  empty.
- The history has **not** been rewritten (no force-push). Any existing clone or
  fork can still read `git show eac6584:.env`. Rewriting history would invalidate
  every clone and was deliberately left out of this change; rotating the key is
  the only fix that protects the account.
- `scripts/check_no_secrets.py` runs in CI against the current tracked files. It
  catches an `.env` being tracked again and common credential shapes, but it
  cannot detect a secret that exists only in history.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting on this repository (Security tab ->
"Report a vulnerability"). Please do not open a public issue for a live credential
or an exploitable bug. If the report is about the Pexels key in history, rotating
it at Pexels is the first step; the history finding is already known.

## Security-relevant behavior

- This is a local desktop Tkinter application. It has no server, login or network
  listener of its own.
- Image search, URL loading and local files are supported. A remote image URL must
  use `http://` or `https://`, must answer with an `image/*` content type, and is
  capped at 20 MB (checked from `Content-Length` and again while streaming).
- Model weights come from torchvision's `IMAGENET1K_V1` enum; no arbitrary model
  URL is fetched.
- Dependencies in `requirements.txt` are pinned to exact versions. The optional
  demo renderer's extra packages are pinned in `requirements-demo.txt`.
- The demo assets in `docs/assets/` were recorded with an image and weights that
  are not committed; they are not evidence that the code reproduces that exact
  run.

## Supported versions

The `main` branch, on Python 3.12 or newer, with the versions pinned in
`requirements.txt`. There are no released versions yet.
