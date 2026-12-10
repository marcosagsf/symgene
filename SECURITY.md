# Security Policy

## Supported Versions

SymGene is research software under active development toward a first stable
release. Security fixes are applied to the latest released version on PyPI and
to `main`.

## Deserialization of saved models and checkpoints

SymGene persists results and checkpoints with Python's `pickle` (via `dill`):

- `SymGeneResult.save()` / `SymGeneResult.load()` — `.sgr` files
- `symgene.save_result()` / `symgene.load_result()` — `.sgr` files
- `SymGeneEvolver.resume()` and the checkpointing in `symgene.io.checkpoint` — `.sgk` files

As with any `pickle`-based format, **loading a file can execute arbitrary
code**. This is standard behaviour for the Python ML ecosystem (joblib,
pickle, most model formats) and is not a bug in SymGene.

**Only load `.sgr` / `.sgk` files that you created yourself or that come from
a source you fully trust.** Never load a model or checkpoint received from an
untrusted or unauthenticated third party.

## Reporting a vulnerability

If you discover a security issue, please report it privately rather than
opening a public issue:

- Email: marcosagsf@gmail.com
- Or use GitHub's private "Report a vulnerability" advisory feature on the
  repository.

Please include a description, affected version(s), and steps to reproduce.
We aim to acknowledge reports within a few days.
