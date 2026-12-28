#!/bin/bash
S=/tmp/claude-1000/s/456378945249/scratchpad; cd /tmp/ba3d
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run(){ nice -n 10 ./blender/blender-4.5.17-linux-x64/blender -b -t 2 --factory-startup --disable-autoexec master.blend -P $S/bake.py -- $S/bake "$@" 2>&1 | grep -E "^B |Error|line " | grep -v "Not freed"; }
run 0 1 2 3 4 5 6 19 21 & run 7 8 9 10 11 20 & run 12 13 14 15 16 & run 17 18 22 23 24 &
run 25 26 27 28 29 30 31 & run 32 33 34 35 & run 36 37 38 39 40 41 &
wait
