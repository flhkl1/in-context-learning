#!/usr/bin/env bash
# Night of Dec 7: off-the-shelf models first, then the learner-1 robustness runs.
bash paper/overnight_instruct.sh > runs/local/overnight_instruct.log 2>&1
bash paper/overnight_dec7.sh > runs/local/overnight_dec7.log 2>&1
echo ALL_DONE
