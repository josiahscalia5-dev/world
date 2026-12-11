#!/bin/bash
source /home/user/venv/bin/activate
cd /home/claude/world
for mode in drop snap; do
python -I benchmarks/tum_rgbd.py /home/user/data/tum/rgbd_dataset_freiburg1_xyz --frames 24 --seconds 10 --start 0 --before default --after "default|video_depth_edges=$mode" --out /home/user/ab/xyz_$mode.png > /home/user/ab/xyz_$mode.log 2>&1
python -I benchmarks/tum_rgbd.py /home/user/data/tum/rgbd_dataset_freiburg1_desk --frames 24 --seconds 10 --start 0 --before default --after "default|video_depth_edges=$mode" --out /home/user/ab/desk_$mode.png > /home/user/ab/desk_$mode.log 2>&1
python -I benchmarks/tum_rgbd.py /home/user/data/tum/rgbd_dataset_freiburg2_desk_with_person --frames 24 --seconds 15 --start 20 --before default --after "default|video_depth_edges=$mode" --out /home/user/ab/fr2_$mode.png > /home/user/ab/fr2_$mode.log 2>&1
done
echo ALLDONE > /home/user/ab/done
