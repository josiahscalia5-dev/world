# Round 4 diagnostic scripts (Claude Duet, 2026-12-11)

Working scripts from the last session, kept so the next session does not redo them. They expect the TUM RGB-D
sequences extracted under /home/user/data/tum/ (download: see ORBIS_HANDOFF.md, Round 4) and the venv at
/home/user/venv. Paths inside are absolute; change them for another machine.

- `run_ab.sh`: A/B of `Settings.video_depth_edges` ("drop", "snap") against the default on the 3 clips.
  Only fr1_xyz and fr1_desk with "drop" finished (results/tum/ab_edges/); fr2 "drop" and all "snap" runs did not run.
- `save_worlds.py`: runs video_to_world with VideoPrep on a clip and pickles the world (local scratch only; the
  pickles are our own files, never load one from elsewhere). Only `world_xyz.pkl` was made, and it is not saved.
- `colour_exp.py`: picture quality on the world's held-out frames (SfM-estimated poses, so no alignment error)
  for different splat densities and for visibility-aware multi-view colour blending.
- `desk_sfm.py`: COLMAP on the fr1_desk keyframes with default and looser registration thresholds.
