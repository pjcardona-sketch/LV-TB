#!/usr/bin/env bash
# Reproduces all simulations, analyses, and figures of the article (about 2.5 h on 2 cores).
set -e
for step in figures iterations kscan sensitivity calibration oat th1 population fig_json; do
  echo "== $step"; python3 lvtb_model.py "$step"
done
python3 lv_core.py > /dev/null && python3 fig_full_vs_core.py && python3 fig_schematic.py
python3 treg_analysis.py && python3 extra_analysis.py && python3 escape_analysis.py
python3 make_plos_figures.py
