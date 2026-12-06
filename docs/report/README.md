# Report

- `cuemind_report.tex` — source. Build: `pdflatex cuemind_report.tex` twice
  (needs `extsizes`, `geometry`, `lmodern`, `amsmath`, `amssymb`, `booktabs`,
  `microtype`, `caption`, `xcolor`, `graphicx`).
- `cuemind_report.pdf` — 5 pages: **main report = pages 1–2**, appendices A–K on 3–5.
- `fig_report.pdf` — Figure 1 (both panels), produced by
  `python experiments/make_report_figures.py`.
- `numbers.txt` — every number quoted in the report, recomputed from
  `results/*/games.jsonl` by the same script.

Two placeholders are marked in red in the PDF and must be filled before
submission: the TA-feedback response (Appendix J) and the team-contribution
split (Appendix K).
