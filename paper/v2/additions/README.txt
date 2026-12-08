Additions to the V2 draft (Dec 7 robustness runs). Paste into your Overleaf project; nothing else changes.

1. robustness.pdf  -> upload to the same folder as budget_curve.pdf.
2. robustness.tex  -> new Results subsection (\label{sec:robust}) with Table tab:robust and Figure fig:robust.
                      Paste after the last Results subsection, before \section{Discussion}.
3. appendix_robustness.tex -> new appendix section (\label{app:robust}) with Table tab:dedup.
                      Paste anywhere in the appendix (e.g. after "The best-subset oracle").
4. limitations_and_testbed.tex -> three short pieces, each marked:
                      (1) a Limitations bullet (models without fine-tuning get 0%),
                      (2) an optional sentence where the learner is introduced (cites min2022metaicl, already in references.bib),
                      (3) an optional abstract sentence (200 loss labels beat 600 relevance labels).
References used that already exist in main.tex: sec:mechanism, app:history.
Checked: main.tex + these pieces compiles with no errors, undefined references or overfull boxes.
robustness.png is only a preview.
Sources: paper/overnight_analysis.py, paper/dose_response.py, paper/plot_robustness.py; results in
experiments/2026-12-07_overnight and paper/results/{overnight,dose_response}.json.
