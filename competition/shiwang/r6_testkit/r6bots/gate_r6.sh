#!/bin/bash
# Golden gate for sim_r6: real demo sessions (opponents 0, live 5 s intervals), then the sim must match them exactly.
# Cases: probe on two windows (one holds the history's 0-RFQ interval 162), probe halting itself on max-risk breaches,
# probe walking the book hard (impact caps), the starter, and 12 intervals each of --rfq-mode max (300 random RFQs every
# interval) and zero (note.md's two load checks). Trades from on_market/on_fill are timing-dependent live (not gated,
# sim flags them). 40 intervals: ~4 min.
# usage (from D:/Inter IIT): bash r6bots/gate_r6.sh [intervals, default 15]
N=${1:-15}; O=results/r6/golden; fails=0
python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 0,1600 --intervals $N --jobs 6 --out $O/probe --port-base 9310 --variants '{"base":{}}' &
python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 300 --intervals $N --out $O/halt --port-base 9320 --variants '{"base":{"halt_after":4}}' &
python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 2500 --intervals $N --out $O/big --port-base 9340 --variants '{"base":{"p_trade":0.9,"max_lots":150,"careful":0}}' &
python r6bots/run_r6.py --bot r6/r6_participant.py --starts 2000 --intervals $N --out $O/starter --port-base 9350 &
python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 700 --intervals 12 --out $O/max --port-base 9360 --rfq-mode max &
python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 1200 --intervals 12 --out $O/zero --port-base 9370 --rfq-mode zero &
wait
python r6bots/golden_r6.py $O/probe/base --bot r6bots/probe_r6.py --intervals $N || fails=$((fails+1))
python r6bots/golden_r6.py $O/halt/base --bot r6bots/probe_r6.py --intervals $N --params '{"halt_after":4}' || fails=$((fails+1))
python r6bots/golden_r6.py $O/big/base --bot r6bots/probe_r6.py --intervals $N --params '{"p_trade":0.9,"max_lots":150,"careful":0}' || fails=$((fails+1))
python r6bots/golden_r6.py $O/starter/base --bot r6/r6_participant.py --intervals $N || fails=$((fails+1))
python r6bots/golden_r6.py $O/max/base --bot r6bots/probe_r6.py --intervals 12 --rfq-mode max || fails=$((fails+1))
python r6bots/golden_r6.py $O/zero/base --bot r6bots/probe_r6.py --intervals 12 --rfq-mode zero || fails=$((fails+1))
echo "GATE DONE: $fails case(s) failed"
exit $fails
