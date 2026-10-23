# Errata to `expected_B9_L12.json` (frozen `281a95e`), each recorded BEFORE any L = 12 job

1. **2026-09-30, `full_run.terminal`: the certificate kind.** The frozen text says
   `CORE_CERTIFIED (--no-truth)`. The code (`OwnerRun.certify`:
   `core_only = not (self.emit and self.census)`) gives **`CERTIFIED`** when the emit
   AND the census are both on, as they are here (`--presat` refuses `--no-census`).
   F-5 was `CORE_CERTIFIED` only because it ran `--no-census` and a standalone census.
   Under `--no-truth` the run prints `P(L) SELF-CONSISTENT — …` and then
   `L=12 P(L) owner-resident: EXACT (…s)` (F-5's log), so "EXACT" stands. The judge
   (`judge_b9_l12.py`, written after this erratum) expects `CERTIFIED`. Found by
   re-reading the frozen text against the code, not by any result.
