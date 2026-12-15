import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh
from plyfile import PlyData


MESH_PALETTE = [
    "#808080",
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#00a6ff",
    "#ff9f1c",
    "#6a994e",
    "#ef476f",
    "#06d6a0",
    "#118ab2",
    "#073b4c",
    "#f94144",
    "#43aa8b",
    "#577590",
    "#9b5de5",
]


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    ply = PlyData.read(path)
    vertex = ply["vertex"]
    xyz = np.stack([np.asarray(vertex[name]) for name in ("x", "y", "z")], axis=1).astype(np.float64)
    opacity = np.asarray(vertex["opacity"], dtype=np.float64) if "opacity" in vertex else None
    semantic_ids = None
    for name in ("semantic_id", "semantic", "semantic_label", "label"):
        if name in vertex:
            semantic_ids = np.asarray(vertex[name], dtype=np.int64)
            break
    return xyz, opacity, semantic_ids


def distribute_sample_budget(capacities: np.ndarray, budget: int) -> np.ndarray:
    """Distribute a point budget proportionally without exceeding group capacities."""
    allocation = np.zeros_like(capacities, dtype=np.int64)
    remaining = min(int(budget), int(capacities.sum()))
    available = capacities.astype(np.int64, copy=True)
    while remaining > 0 and np.any(available > 0):
        active = available > 0
        weights = available[active].astype(np.float64)
        raw = remaining * weights / weights.sum()
        addition = np.minimum(available[active], np.floor(raw).astype(np.int64))
        active_ids = np.flatnonzero(active)
        if not np.any(addition):
            order = active_ids[np.argsort(-weights)]
            take = min(remaining, order.shape[0])
            allocation[order[:take]] += 1
            available[order[:take]] -= 1
            remaining -= take
            continue
        allocation[active_ids] += addition
        available[active_ids] -= addition
        remaining -= int(addition.sum())
    return allocation


def choose_points(
    xyz: np.ndarray,
    opacity: np.ndarray | None,
    semantic_ids: np.ndarray,
    max_points: int,
    min_points_per_group: int,
) -> np.ndarray:
    if xyz.shape[0] <= max_points:
        return np.arange(xyz.shape[0])

    unique_ids, group_sizes = np.unique(semantic_ids, return_counts=True)
    if max_points < unique_ids.shape[0]:
        raise ValueError(
            f"--max-points ({max_points}) must be at least the number of "
            f"semantic groups ({unique_ids.shape[0]})."
        )

    # Reserve samples for small/thin links before distributing the remaining
    # budget proportionally. This guarantees that every semantic group is shown.
    allocation = np.ones(unique_ids.shape[0], dtype=np.int64)
    reserve_capacities = np.minimum(
        group_sizes - allocation,
        max(1, min_points_per_group) - allocation,
    )
    reserve_budget = min(max_points - int(allocation.sum()), int(reserve_capacities.sum()))
    allocation += distribute_sample_budget(reserve_capacities, reserve_budget)
    remaining_budget = max_points - int(allocation.sum())
    allocation += distribute_sample_budget(group_sizes - allocation, remaining_budget)

    rng = np.random.default_rng(42)
    selected = []
    for semantic_id, sample_count in zip(unique_ids, allocation):
        group_indices = np.flatnonzero(semantic_ids == semantic_id)
        if sample_count >= group_indices.shape[0]:
            selected.append(group_indices)
            continue
        if opacity is None:
            selected.append(rng.choice(group_indices, size=sample_count, replace=False))
            continue

        high_count = sample_count // 2
        local_order = np.argsort(opacity[group_indices])
        high = group_indices[local_order[-high_count:]] if high_count > 0 else np.empty(0, dtype=np.int64)
        rest = group_indices[local_order[:-high_count]] if high_count > 0 else group_indices
        random_count = sample_count - high_count
        random_ids = rng.choice(rest, size=random_count, replace=False)
        selected.append(np.concatenate([high, random_ids]))
    return np.sort(np.concatenate(selected))


def compact_random_faces(mesh: trimesh.Trimesh, max_faces: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if faces.shape[0] > max_faces:
        rng = np.random.default_rng(seed)
        face_ids = np.sort(rng.choice(faces.shape[0], size=max_faces, replace=False))
        faces = faces[face_ids]

    unique_vertices, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    compact_vertices = vertices[unique_vertices]
    compact_faces = inverse.reshape(-1, 3)
    return compact_vertices, compact_faces


def mesh_edge_lines(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_edges: int,
    seed: int,
) -> tuple[list[float], list[float], list[float]]:
    if max_edges <= 0 or faces.size == 0:
        return [], [], []
    edges = np.concatenate(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if edges.shape[0] > max_edges:
        rng = np.random.default_rng(seed)
        edges = edges[np.sort(rng.choice(edges.shape[0], size=max_edges, replace=False))]

    x = []
    y = []
    z = []
    for a, b in edges:
        pa = vertices[a]
        pb = vertices[b]
        x.extend([float(pa[0]), float(pb[0]), None])
        y.extend([float(pa[1]), float(pb[1]), None])
        z.extend([float(pa[2]), float(pb[2]), None])
    return x, y, z


def infer_group_id_name(path: Path) -> tuple[int | None, str]:
    stem = path.stem
    if len(stem) > 3 and stem[:2].isdigit() and stem[2] == "_":
        return int(stem[:2]), stem[3:]
    return None, stem


def load_mesh_groups(mesh_dir: Path) -> tuple[dict[str, trimesh.Trimesh], dict[int, str]]:
    groups = {}
    semantic_names = {0: "unassigned"}
    for path in sorted(mesh_dir.glob("*.ply")):
        group_id, name = infer_group_id_name(path)
        groups[name] = trimesh.load_mesh(path, process=False)
        if group_id is not None:
            semantic_names[group_id] = name
    if not groups:
        raise FileNotFoundError(f"No .ply mesh groups found under {mesh_dir}")
    return groups, semantic_names


def semantic_labels(
    semantic_ids: np.ndarray,
    semantic_names: dict[int, str],
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(semantic_ids, dtype=np.int64)
    labels = np.asarray(
        [semantic_names.get(int(semantic_id), f"semantic_{int(semantic_id)}") for semantic_id in ids],
        dtype=object,
    )
    return ids, labels


def semantic_color(semantic_id: int) -> str:
    if semantic_id <= 0:
        return MESH_PALETTE[0]
    return MESH_PALETTE[((semantic_id - 1) % (len(MESH_PALETTE) - 1)) + 1]


def add_mesh3d(
    fig: go.Figure,
    name: str,
    mesh: trimesh.Trimesh,
    color: str,
    max_mesh_faces: int,
    max_mesh_edges: int,
    mesh_opacity: float,
    edge_opacity: float,
    seed: int,
) -> int:
    vertices, faces = compact_random_faces(mesh, max_mesh_faces, seed=seed)
    fig.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            name=name,
            legendgroup=name,
            color=color,
            opacity=mesh_opacity,
            flatshading=False,
            lighting={
                "ambient": 0.38,
                "diffuse": 0.78,
                "specular": 0.18,
                "roughness": 0.82,
                "fresnel": 0.08,
            },
            lightposition={"x": 1000, "y": 1000, "z": 1200},
            hoverinfo="name",
            showlegend=True,
        )
    )
    num_traces = 1
    edge_x, edge_y, edge_z = mesh_edge_lines(vertices, faces, max_mesh_edges, seed=seed + 200)
    if edge_x:
        fig.add_trace(
            go.Scatter3d(
                x=edge_x,
                y=edge_y,
                z=edge_z,
                mode="lines",
                name=f"{name} edges",
                legendgroup=name,
                line={"color": f"rgba(20, 20, 20, {edge_opacity})", "width": 1.25},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        num_traces += 1
    return num_traces


def build_figure(
    points: np.ndarray,
    point_semantic_ids: np.ndarray,
    point_semantic_labels: np.ndarray,
    groups: dict[str, trimesh.Trimesh],
    semantic_names: dict[int, str],
    max_mesh_faces: int,
    max_mesh_edges: int,
    mesh_opacity: float,
    edge_opacity: float,
    point_size: float,
) -> tuple[go.Figure, list[str]]:
    fig = go.Figure()
    trace_roles = []

    point_group_keys = sorted(
        set(zip(point_semantic_ids.tolist(), point_semantic_labels.tolist())),
        key=lambda item: (item[0] < 0, item[0], item[1]),
    )
    for semantic_id, semantic_label in point_group_keys:
        mask = (point_semantic_ids == semantic_id) & (point_semantic_labels == semantic_label)
        if not np.any(mask):
            continue
        customdata = np.column_stack(
            [
                np.full(np.count_nonzero(mask), semantic_id, dtype=np.int64),
                np.full(np.count_nonzero(mask), semantic_label, dtype=object),
            ]
        )
        fig.add_trace(
            go.Scatter3d(
                x=points[mask, 0],
                y=points[mask, 1],
                z=points[mask, 2],
                mode="markers",
                name=f"points: {semantic_label} ({np.count_nonzero(mask):,})",
                legendgroup=semantic_label,
                marker={
                    "size": point_size,
                    "color": semantic_color(int(semantic_id)),
                    "opacity": 0.9,
                },
                customdata=customdata,
                hovertemplate=(
                    "semantic=%{customdata[1]} (%{customdata[0]})<br>"
                    "x=%{x:.4f}<br>"
                    "y=%{y:.4f}<br>"
                    "z=%{z:.4f}<extra></extra>"
                ),
                showlegend=True,
            )
        )
        trace_roles.append("semantic_points")

    for idx, (name, mesh) in enumerate(groups.items()):
        semantic_id = next((group_id for group_id, group_name in semantic_names.items() if group_name == name), idx + 1)
        color = semantic_color(int(semantic_id))
        num_traces = add_mesh3d(
            fig,
            name,
            mesh,
            color,
            max_mesh_faces=max_mesh_faces,
            max_mesh_edges=max_mesh_edges,
            mesh_opacity=mesh_opacity,
            edge_opacity=edge_opacity,
            seed=100 + idx,
        )
        trace_roles.extend(["mesh"] * num_traces)

    fig.update_layout(
        title="Robot Semantic Segmentation Overlay",
        scene={
            "aspectmode": "data",
            "xaxis": {"title": "x"},
            "yaxis": {"title": "y"},
            "zaxis": {"title": "z"},
        },
        legend={"itemsizing": "constant"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig, trace_roles


def write_html(fig: go.Figure, trace_roles: list[str], output_html: Path) -> None:
    roles_js = repr(trace_roles)
    post_script = f"""
const graph = document.getElementById('{{plot_id}}');
const traceRoles = {roles_js};
let viewMode = 'points';

const controls = document.createElement('div');
controls.className = 'overlay-controls';
controls.innerHTML = `
  <div class="control-group" data-control-group="view">
    <button type="button" data-view="all">All</button>
    <button type="button" data-view="points">Points</button>
    <button type="button" data-view="mesh">Mesh</button>
  </div>
`;

const style = document.createElement('style');
style.textContent = `
  .overlay-controls {{
    position: fixed;
    left: 14px;
    top: 14px;
    z-index: 1000;
    display: flex;
    gap: 10px;
    align-items: center;
    font-family: Arial, sans-serif;
  }}
  .overlay-controls .control-group {{
    display: inline-flex;
    gap: 4px;
    padding: 4px;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid rgba(0, 0, 0, 0.18);
    border-radius: 6px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
  }}
  .overlay-controls button {{
    border: 0;
    border-radius: 4px;
    padding: 6px 10px;
    background: transparent;
    color: #222;
    cursor: pointer;
    font-size: 13px;
  }}
  .overlay-controls button.active {{
    background: #1f77b4;
    color: white;
  }}
`;
document.head.appendChild(style);
graph.parentNode.insertBefore(controls, graph);

function traceVisible(role) {{
  const showPoints = viewMode === 'all' || viewMode === 'points';
  const showMesh = viewMode === 'all' || viewMode === 'mesh';
  if (role === 'mesh') return showMesh;
  if (role === 'semantic_points') return showPoints;
  return false;
}}

function titleForMode() {{
  if (viewMode === 'mesh') return 'Posed MJCF Mesh';
  if (viewMode === 'points') return 'Robot Semantic Groups';
  return 'Robot Semantic Segmentation Overlay';
}}

function updateActiveButtons() {{
  controls.querySelectorAll('[data-view]').forEach((button) => {{
    button.classList.toggle('active', button.dataset.view === viewMode);
  }});
}}

function applyVisibility() {{
  Plotly.restyle(graph, {{visible: traceRoles.map(traceVisible)}});
  Plotly.relayout(graph, {{title: {{text: titleForMode()}}}});
  updateActiveButtons();
}}

controls.querySelectorAll('[data-view]').forEach((button) => {{
  button.addEventListener('click', () => {{
    viewMode = button.dataset.view;
    applyVisibility();
  }});
}});
applyVisibility();
"""
    html = fig.to_html(
        include_plotlyjs=True,
        full_html=True,
        post_script=post_script,
    )
    output_html.write_text(html, encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create an interactive semantic-group HTML overlay from an "
            "already labeled robot point cloud and posed meshes."
        )
    )
    parser.add_argument("--point-ply", required=True)
    parser.add_argument("--mesh-dir", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--max-points", type=int, default=80000)
    parser.add_argument("--min-points-per-group", type=int, default=256)
    parser.add_argument("--max-mesh-faces-per-group", type=int, default=6000)
    parser.add_argument("--max-mesh-edges-per-group", type=int, default=0)
    parser.add_argument("--mesh-opacity", type=float, default=0.95)
    parser.add_argument("--mesh-edge-opacity", type=float, default=0.7)
    parser.add_argument("--point-size", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = parse_args()
    point_path = Path(args.point_ply).resolve()
    mesh_dir = Path(args.mesh_dir).resolve()
    output_html = Path(args.output_html).resolve()

    xyz, opacity, semantic_ids = load_points(point_path)
    if semantic_ids is None:
        raise ValueError(f"{point_path} has no semantic_id field.")
    assigned = (semantic_ids > 0) & np.isfinite(xyz).all(axis=1)
    if not np.any(assigned):
        raise ValueError(f"{point_path} has no assigned finite semantic points.")
    assigned_indices = np.flatnonzero(assigned)
    local_point_ids = choose_points(
        xyz[assigned],
        opacity[assigned] if opacity is not None else None,
        semantic_ids[assigned],
        args.max_points,
        args.min_points_per_group,
    )
    point_ids = assigned_indices[local_point_ids]
    points = xyz[point_ids]
    selected_semantic_ids = semantic_ids[point_ids]

    groups, mesh_semantic_names = load_mesh_groups(mesh_dir)
    point_semantic_ids, point_semantic_labels = semantic_labels(
        selected_semantic_ids,
        mesh_semantic_names,
    )

    fig, trace_roles = build_figure(
        points,
        point_semantic_ids,
        point_semantic_labels,
        groups,
        mesh_semantic_names,
        max_mesh_faces=args.max_mesh_faces_per_group,
        max_mesh_edges=args.max_mesh_edges_per_group,
        mesh_opacity=args.mesh_opacity,
        edge_opacity=args.mesh_edge_opacity,
        point_size=args.point_size,
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    write_html(fig, trace_roles, output_html)
    print(
        f"Wrote {output_html}: {points.shape[0]} semantic points, "
        f"{np.unique(point_semantic_ids).shape[0]} point groups, "
        f"{len(groups)} mesh groups.",
        flush=True,
    )


if __name__ == "__main__":
    main()
