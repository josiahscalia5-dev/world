import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, "/home/claude/world")
import numpy as np, pycolmap
from PIL import Image
from benchmarks.tum_rgbd import load_tum
from orbis.pipelines.video_prep import VideoPrep, prepare_frames
clip = load_tum("/home/user/data/tum/rgbd_dataset_freiburg1_desk", 96, 10, 0, width=480)
frames, fid, ov, info = prepare_frames(list(clip.frames), VideoPrep(), 24, lambda *a: None)
print("kept", len(frames), fid)
np.save("/home/user/diag/desk_fid.npy", np.array(fid))
work = Path(tempfile.mkdtemp()); img = work/"images"; img.mkdir()
for i, f in enumerate(frames): Image.fromarray(f).save(img/f"{i:04d}.png")
db = work/"db.db"; r = pycolmap.ImageReaderOptions(); r.camera_model = "PINHOLE"
pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=r, device=pycolmap.Device.cpu)
pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
d = pycolmap.Database.open(str(db)) if hasattr(pycolmap.Database, "open") else pycolmap.Database(str(db))
for variant in ("default", "loose"):
    o = pycolmap.IncrementalPipelineOptions()
    if variant == "loose":
        o.mapper.abs_pose_min_num_inliers = 15; o.mapper.abs_pose_min_inlier_ratio = 0.15; o.min_num_matches = 10
    (work/variant).mkdir()
    t = time.time(); recs = pycolmap.incremental_mapping(db, img, work/variant, options=o)
    print(variant, round(time.time()-t,1), "s", [(k, sorted(int(Path(im.name).stem) for im in rc.images.values() if im.has_pose)) for k, rc in recs.items()])
# two-view geometry inlier counts between neighbours
tvg = d.read_two_view_geometries() if hasattr(d, "read_two_view_geometries") else None
if tvg is not None:
    pairs, geoms = tvg
    for (a, b), g in zip(pairs, geoms):
        if abs(a-b) <= 2: print("pair", a-1, b-1, g.inlier_matches.shape[0])
