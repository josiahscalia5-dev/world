import sys, pickle
sys.path.insert(0, "/home/claude/world")
from benchmarks.tum_rgbd import load_tum
from benchmarks.run_video_suite import _models_and_settings
from orbis.pipelines.video import video_to_world
from orbis.pipelines.video_prep import VideoPrep
specs = {"xyz": ("rgbd_dataset_freiburg1_xyz", 10, 0), "desk": ("rgbd_dataset_freiburg1_desk", 10, 0), "fr2": ("rgbd_dataset_freiburg2_desk_with_person", 15, 20)}
models, s = _models_and_settings()
for name in sys.argv[1:]:
    seq, sec, st = specs[name]
    clip = load_tum(f"/home/user/data/tum/{seq}", 96, sec, st, width=480)
    w = video_to_world(f"tum:{name}", models, s, max_frames=24, frames=list(clip.frames), prep=VideoPrep(), log=lambda *a: None)
    w.memory = None
    pickle.dump({"world": w, "clip": clip}, open(f"/home/user/diag/world_{name}.pkl", "wb"))
    print(name, len(w.views), len(w.gaussians), w.meta["holdout_views"], flush=True)
