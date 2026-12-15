# Documentation

- [Installation](installation.md): the `SPACES` conda environment and the model weights
- [Pipeline](pipeline.md): DROID to target robots, in one command or stage by stage; adding a
  target robot; the configuration file
- [Simulation test bed](sim.md): the pipeline in MuJoCo, from scripted demonstrations to pi05
  training and closed-loop evaluation
- [Retargeting configs](../configs/cei/README.md): authoring a robot's contact points and
  penetration spheres

## Repository layout

```
SPACES/
├── src/spaces/     # dataset· masking· inpainting· extrinsic· fitting· cei· rendering· pipeline· sim
├── configs/      # spaces.yaml· spaces.full.yaml· cei/<embodiment> contact points· openpi/ (simulation pi05 configs)
├── scripts/      # env bootstrap· DROID download· filter· export· annotations· simulation robot builders
├── assets/<target>/  # mjcf/ (MuJoCo)· data/ (render inputs)· robogs/ (Gaussians, untracked)
├── thirdparty/   # gsplat· fused-ssim· pycolmap· ProPainter (submodules) + robogs· sam3 (vendored)
├── docs/         # installation, pipeline and simulation test bed guides
├── tests/        # CPU test suite (no GPU/weights needed)
└── data/         # (gitignored) datasets
```

CPU tests run without a GPU or weights: `python tests/test_config.py`,
`python tests/test_layout.py`, `python tests/test_stream_order.py`, `python tests/test_sim.py`.
