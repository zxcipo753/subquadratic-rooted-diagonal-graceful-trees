# Sub-Quadratic Rooted Diagonal Graceful Span for Arbitrary Trees and Linear Span for Arbitrary Spiders

**Authors**: Peiwei Wu, Qian Peng (`qianpeng@student.unimelb.edu.au`, corresponding author)

## Overview

A rooted $m$-vertex tree $(S, r)$ admits an exact graceful labeling of the padded tree obtained by attaching $N + 1 - m$ pendant leaves to $r$ if and only if $S$ admits a **rooted diagonal labeling** $f : V(S) \to \{0, 1, \dots, N\}$ with $f(r) = 0$ and $V^+(f) = E^-(f)$. This repository provides the manuscript and standalone exact-arithmetic verifier for four deterministic, unconditional theorems on $B_{\mathrm{diag}}(S, r)$:

1. **Sub-quadratic universal bound (Theorem 1.2)**: $B_{\mathrm{diag}}(m) = O\bigl(m^{2 - 1/65537}\bigr)$ for every rooted $m$-vertex tree (completely arbitrary maximum degree and height), proved via **two-anchor virtual-edge skipping**, **partial promotion** at low vertices, factor-$\{1, 2, 4\}$-avoiding hyperplane selection, and a universal two-level deferred finish. Consequently, every tree formed by attaching pendant leaves to the root of an arbitrary core of order $m \le c\, n^{1/(2 - 1/65537)}$ is exactly graceful.
2. **Exact linear span for arbitrary spiders (Theorem 1.3)**: $B_{\mathrm{diag}}(S, r) \le 16 \cdot 10^9 (m + 1)$ for every $m$-vertex spider $S$ of arbitrary mixed arm lengths and arbitrary root $r$ (central or non-central), via decreasing-remaining-task-size scheduling and lazy arm initialization. Consequently, every tree formed by padding a linear-sized arbitrary spider core with pendant leaves at any single vertex is exactly graceful.
3. **Explicit quadratic-logarithmic and tree-profile bounds (Theorem 1.4)**: $B_{\mathrm{diag}}(m) \le 3 \cdot 10^6 m^2 \lceil \log_2(2m) \rceil$ via zero-halving $k$-branching blocks and prime-divisor progression avoidance, plus a tree-profile bound yielding linear span $O_d(m)$ for complete binary and ternary trees (at any root, via the lowest-common-ancestor depth sum) and $O(m\log^2 m)$ for edge-subdivided binary trees.
4. **Bit-length linear packing (Theorem 1.5)**: $B_{\mathrm{diag}}(S, r) \le 1000(m-1)$ for center-rooted mixed spiders with arm lengths $P_i = 2^{q_i} - 1$ ($q_i \ge 3$ odd), via an explicit bit-length formula and modulo-$5$ dyadic scale recovery.

## Contents

- `subquadratic_rooted_diagonal_graceful_trees.pdf` — compiled manuscript
- `subquadratic_rooted_diagonal_graceful_trees.tex` — LaTeX source
- `verify_graceful_diagonal.py` — standalone pure Python 3 standard-library verifier (zero external packages, zero `assert` statements, byte-identical output under `python3 -I -B` and `python3 -O`)
- `CITATION.cff` — citation metadata
- `.zenodo.json` — Zenodo deposit metadata
- `SHA256SUMS.txt` — SHA-256 checksums

## Reproducing the Verification

Requirements: Python 3.10+ (standard library only; no NumPy, SymPy, or external solvers).

```bash
python3 -I -B verify_graceful_diagonal.py
python3 -O verify_graceful_diagonal.py
```

Both invocations produce byte-identical output and verify:
- Theorem 1.4 ($O(m^2\log m)$ branching-block algorithm) across 33 adversarial trees up to $m = 90$ plus explicit padded $[0, N]$ exact graceful checks;
- Theorem 1.5 (bit-length formula) across 6 mixed dyadic-length spiders up to $m = 868$;
- Theorem 1.2 (all asymptotic inequalities at $u = 65536$ in exact rational/integer arithmetic, the 13-edge worked numerical virtual-edge substitution, the exact theorem-parameter $s = 2^{14}$ proper partial-promotion regression certifying $k = 1$, plus live end-to-end execution of the two-anchor virtual-edge skipping, partial-promotion, hyperplane, and two-level finishing engine at scaled test parameters $\alpha = 4/5, \varepsilon = 1/100$ across 34 adversarial trees);
- Theorem 1.3 (exact linear-span arbitrary-spider algorithm across 77 spider-root configurations covering arbitrary arm lengths and both central and non-central roots).

## Author Contributions and Use of AI

Peiwei Wu and Qian Peng conceived the research program, posed the rooted diagonal graceful-span problems, directed the proof strategy, and take responsibility for the content of the paper. AI assistants (Codex and Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
