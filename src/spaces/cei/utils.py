"""Trajectory visualisation helper (plotly). Ported from DiffuCE (diffuce/cei/utils.py).

``plotly`` is imported lazily so importing this module does not require it.
"""

import numpy as np
import torch


def vis_traj(model, robot_ctrls, color="lightblue"):
    """Build plotly traces for a robot pose sequence + its functional areas."""
    import plotly.graph_objects as go

    data_vis = []
    func_areas = []
    for i, robot_ctrl in enumerate(robot_ctrls):
        if isinstance(robot_ctrl, np.ndarray):
            robot_ctrl = torch.from_numpy(robot_ctrl).float().to(model.device)
        elif isinstance(robot_ctrl, torch.Tensor):
            robot_ctrl = robot_ctrl.float().to(model.device)
        model.set_parameters(robot_ctrl.unsqueeze(0))
        func_area = model.get_functional_representation().squeeze(0)[..., :3].cpu().numpy()
        func_areas.append(func_area)
        if i == 0:
            data_vis += model.get_plotly_data(0, color=color)
        elif i == len(robot_ctrls) - 1:
            data_vis += model.get_plotly_data(0, color=color, opacity=0.1)
    func_areas = np.stack(func_areas, axis=1)

    func_traces = []
    for i in range(func_areas.shape[0]):
        s = np.arange(func_areas.shape[1]) / func_areas.shape[1]
        func_traces.append(
            go.Scatter3d(
                x=func_areas[i, :, 0],
                y=func_areas[i, :, 1],
                z=func_areas[i, :, 2],
                marker=dict(size=2, color=s, colorscale="Viridis"),
                line=dict(color="darkblue", width=1),
                name=f"Functional_Area_{i}",
            )
        )
    return data_vis + func_traces
