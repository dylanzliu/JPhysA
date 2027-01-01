# A posteriori error certificates for truncations of the functional renormalisation group

Code and data for the article.

Python 3.12, numpy 2.0, mpmath, matplotlib, python-flint 0.9.0.

To recompute everything, from the directory `code`:

    bash run_all.sh
    python3 exact_d0.py
    python3 rho_scan.py
    python3 check_residual.py
    python3 make_tables.py
    python3 make_figure.py

`run_all.sh` runs two certificates at a time; `JOBS=8 bash run_all.sh` runs eight.
A single certificate is `python3 certify.py DIM N`, with `DIM` = 0 or 3 and `N` the order of
the vertex expansion. The option `--mu1` uses 1 + u'' >= 1 in d = 3.

- `results/cert`: certificates, one file for each `DIM` and `N`
- `results/*.json`: reference solutions, closed-form check, admissible radii, residuals
- `src`: tables, numbers and figure 1 of the article
