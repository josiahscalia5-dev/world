"""Differentiable CPU splat rendering and photometric refinement of splat worlds (Claude Duet, round 5).

``splat_torch.render`` is a pure-PyTorch version of ``orbis.geometry.raster.render_gaussians`` (same EWA projection,
same front-to-back alpha compositing, same 0.3 px blur and alpha limits), so gradients flow to colour, opacity,
scale and position. ``refine.refine_splats`` optimises a world's splats against its captured photos and keeps the
result only if held-out views (never used for training) improve.

No CUDA, no non-commercial code (Inria 3DGS is not used; this is written from the published image-formation model).
"""
