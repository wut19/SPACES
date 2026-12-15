"""Simulation test bed for SPACES.

A scripted Franka + Robotiq expert collects pick-and-place demonstrations in MuJoCo and
writes them as CEI episodes (``ext1/ext2/wrist1.mp4`` + ``<ep>.json``), the format
``spaces.dataset.droid2cei`` produces from real DROID data. The ordinary SPACES stages then
convert them to a target robot (``ur7e_xhand``), which a policy trained on the result
drives in the same simulated scene.

    collect   python -m spaces.sim.collect    scripted demos -> CEI episodes (+ ground truth)
    convert   python -m spaces.sim.convert    masks, inpainting, retargeting, render, export
    evaluate  python -m spaces.sim.eval       closed-loop rollouts of a policy, or replays

See docs/sim.md for the full workflow.
"""
