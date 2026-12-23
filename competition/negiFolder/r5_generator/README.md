# r5_synth_v0_1
python make_sets.py --out sets --n-train 25 --n-test 10 --stress-n 5     # about 0.6 s per session; 25+10 baseline + 14 stress x 10 = 175 sessions, about 0.5 GB
python check_sets.py sets
python validate.py 12 baseline 5000                                       # generated vs history
python gen_r5.py --scenario flip_TC8R --n 3 --out out                      # single scenario
Files: gen_r5.py, common.py, calibrate.py, validate.py, make_sets.py, check_sets.py, r5/ (kit history used for calibration), R5_synthetic_data.md (method), validation_baseline_12.txt.
Python 3 with numpy and pandas only.
