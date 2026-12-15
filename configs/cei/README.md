# configs/cei — Cross-Embodiment Interface configs

`spaces.cei` aligns a **source** embodiment's action sequence to a **target**
embodiment by matching their *functional representations* — hand-selected
**contact points** on each link — and optionally penalises self-penetration via
hand-placed **penetration spheres** (per-point radius). Author both with the
web GUI's two modes:

```bash
python -m spaces.cei.functional_calibration --embodiment <name> --host 0.0.0.0 --port 8001
# open http://<server-ip>:8001/
# - "Contact"        mode: click a link surface to drop a contact point.
# - "Penetration+r"  mode: click a link surface to drop a sphere at the
#                    current radius slider; existing spheres render at their
#                    stored radius.
# - Save writes both JSONs below.
```

You can also hand-write the JSON files and drop them here.

## Files (per registered embodiment `<name>` in `spaces.cei.embodiments.EMBODIMENTS`)

```
configs/cei/<name>/contact_points.json        # required for functional alignment
configs/cei/<name>/penetration_points.json    # optional (self-penetration loss)
```

The legacy flat-name layout
(`configs/cei/<name>_contact_points.json` /
`configs/cei/<name>_penetration_points.json`) is still **read** as a fallback,
but the calibration GUI always **writes** the new per-embodiment dir layout.

### Contact-points format

A map from **link name** (matching `pytorch_kinematics.build_chain_from_*`) to a
list of `[x, y, z]` points in that link's local frame (metres):

```json
{
  "link_name_a": [[0.01, 0.0, 0.02], [0.0, 0.01, 0.02]],
  "link_name_b": [[0.0, 0.0, 0.0]]
}
```

`contact_points` define the surface region used for cross-embodiment matching
(e.g. fingertip pads / gripper inner faces). Each point's surface normal is
taken from the nearest mesh triangle. If `contact_points.json` is absent,
the functional representation is empty and alignment has nothing to optimise —
so these are required to run.

### Penetration-points format

A map from link name to a list of **`[x, y, z, r]`** rows — point in link-local
frame plus its sphere radius `r` (metres):

```json
{
  "left_follower":  [[0.0, 0.0, 0.02, 0.012], [0.0, 0.005, 0.02, 0.008]],
  "right_follower": [[0.0, 0.0, 0.02, 0.012]]
}
```

The self-penetration energy penalises any pair of spheres `i, j` whose centres
are closer than `r_i + r_j`. **Legacy 3-element rows** `[x, y, z]` are still
accepted and default to `r = 0.01 m` (matching the historical 0.02 m pair
threshold), so older configs keep working.

## Registered embodiments

| name | MJCF (under `assets/`) |
|------|----------------------------------------------|
| `robotiq_2f85` | `franka_robotiq/2f85.xml` |
| `franka_robotiq` | `franka_robotiq/panda_2f85.xml` |
| `franka_leap` | `franka_leap/panda_leap.xml` |
| `linkerhand_l10_right` | `linkerhand_l10_right/linkerhand_l10_right.xml` |
| `fr3v2_leaphand` | `fr3v2_leaphand/fr3v2_leaphand.xml` |
| `fr3v2_ruihand` | `fr3v2_ruihand/fr3v2_ruihand.xml` |
| `fr3v2_xhand` | `fr3v2_xhand/fr3v2_xhand.xml` |
| `ur7e_leaphand` | `ur7e_leaphand/ur7e_leaphand.xml` |
| `ur7e_ruihand` | `ur7e_ruihand/ur7e_ruihand.xml` |
| `ur7e_xhand` | `ur7e_xhand/ur7e_xhand.xml` |

## Usage sketch

```python
from spaces.cei.embodiments import build_cei, align, load_cei_episode_actions

src_poses = load_cei_episode_actions("data/droid_cei/<ep>/<ep>/<ep>.json")  # source actions
tgt = align("robotiq_2f85", "linkerhand_l10_right", src_poses, sequential=True)
```

Runtime deps (torch 2.5.1 / CUDA 12.1) are installed by the one-shot
`scripts/create_spaces_env.sh` into the unified **`SPACES`** env — including
`pytorch_kinematics`, `mujoco`, `torchsdf`, and `pytorch3d` (optional, only if
`n_surface_points > 0`). No separate install is needed; just
`conda activate SPACES`.

If you set things up manually and the `torchsdf` wheel installs only `_C.so`
(no Python wrapper), copy the repo's `torchsdf/*.py` next to the installed
`_C.so`. `mujoco` is required by `pytorch_kinematics.mjcf`, and a CUDA GPU is
needed for the SDF normal computation.

---

## `contact_groups.json` — which region opposes which (optional)

Alignment normally matches the two embodiments' contact points as **one pooled
cloud**: every target point minimises its distance to the whole source cloud.
That is ambiguous when the two hands have different numbers of contact regions.
Retargeting the Robotiq 2F-85 — two small pads whose normals face each other at
cos −0.99 — onto a multi-finger hand pulls every fingertip into those two
patches, and nothing in the cost says which finger belongs to which pad.

`configs/cei/<embodiment>/contact_groups.json` removes the ambiguity by naming
the functional regions:

```json
{"groups": {"thumb":   ["leaphand_thumb_fingertip"],
            "fingers": ["leaphand_fingertip", "leaphand_fingertip_2",
                        "leaphand_fingertip_3"]}}
```

When **both** embodiments of a pair declare the **same number** of groups, the
chamfer is computed within matched groups instead of over the pooled cloud. The
pairing is a bijection resolved by trying every permutation and keeping the
cheapest, decided on the cost summed over the whole batch — so which pad a group
takes comes from the data (it cannot come out mirrored) and every frame in a
slice agrees. Declaring groups on only one side is ignored, with a warning.
`align_dataset --no_contact_groups` forces pooling.

It is **refused together with `--emd_weight > 0`**: the Sinkhorn EMD term is
still pooled, so it would reinstate exactly the ambiguity the groups remove.

**Which hands need this was measured, not reasoned.** The symptom is one
finger defecting to the thumb's pad, diagnosed as the *spread* of the per-finger
distances to the thumb tip over an aligned episode:

| target | pooled (mm) | spread/mean | grouped |
|---|---|---|---|
| `ur7e_leaphand` | 49 / 92 / 115 | **0.77** ← index defected | 94 / 95 / 80 → 0.17 |
| `ur7e_xhand` | 99 / 108 / 108 / 115 | 0.15 | 97 / 97 / 96 / 104 → 0.08 |
| `ur7e_ruihand` | 74 / 80 / 79 / 86 | 0.15 | 60 / 76 / 76 / 84 → 0.32 |

The LEAP hand is the one whose fingers sit **unevenly** about the thumb — at the
zero pose 223 / 248 / 280 mm, a 57 mm spread across only three fingers, so the
index is distinctly the cheapest to recruit. ruihand's four sit within 16 mm of
each other, so there is no cheap choice and no defection. xhand and ruihand were
therefore already correct pooled, and grouping them is a mixed trade that costs
more than it buys (xhand: gripper correlation +0.442 → +0.324 and 1 → 4 joints
tracking the gripper backwards, for no geometric gain). Among the production targets,
`contact_groups.json` therefore exists for `franka_robotiq`, `ur7e_leaphand`, `fr3v2_leaphand`,
`ur7e_wujihand` and `fr3v2_wujihand` — the wujihand pair for the same uneven-thumb
reason as LEAP, measured at a 61 mm spread.

**The zero-pose spread is a symptom, not a predictor — `fr3v2_inspirehand` is the
counter-example.** By the geometric criterion it is the *most* uneven of the fr3v2
hands, so grouping should have helped it; measured, grouping makes every pose metric
worse and inverts the thumb:

| `fr3v2_inspirehand` | grasp mm | grasp ° | median ° | p90 ° | jnt_sat | thumb corr |
|---|---|---|---|---|---|---|
| **pooled** (shipped) | **30.9** | **15.7** | **10.7** | **25.7** | **0.003** | **+0.609** |
| grouped, thumb vs 4 fingers | 43.0 | 28.7 | 29.1 | 40.7 | 0.018 | −0.334 |
| grouped, thumb vs index+middle | 47.4 | 31.0 | 29.7 | 43.6 | **0.130** | −0.319 |

Its zero-pose finger→thumb distances are 96.6 / 110.7 / 126.4 / 143.0 mm — a 46.4 mm
spread on a 119.2 mm mean, ratio **0.39**, against `fr3v2_wujihand`'s 0.36 and
`fr3v2_leaphand`'s 0.24. So the criterion that selected the other two selects this one
too, and is wrong. Grouping instead *causes* here the very defect it removes
elsewhere: the thumb flips from +0.609 to −0.334, closing while the source opens. The
pinch variant is worse again, with 13 % of joint samples pinned at a limit against
0.3 % pooled — the hand being asked to reach where it cannot.

Both conditions reproduced **bit-identically** on a re-run, so none of that is
optimiser noise. Reproduce with:

```bash
python scripts/score_alignment.py --geometry --targets fr3v2_inspirehand   # the criterion
python scripts/score_alignment.py --episode <ep.json> --targets fr3v2_inspirehand
```

Read the table the other way round and it says something useful: grouping helps only
where pooled matching is *observably* defecting, which has to be checked on an aligned
episode. Uneven geometry is what makes defection possible, not what makes it happen.

Grouping is not free even where it helps: constraining the three fingers to one
pad makes them crowd each other, and on `ur7e_leaphand` worst self-penetration
went −19.5 → −23.0 mm. The four fingertip links carry no penetration points, so
the optimiser cannot see those collisions — author some if it matters.

> Caveat: one episode per embodiment. The per-hand conclusion is a comparison at
> fixed settings, not a dataset-wide result.

**Variants.** `align_dataset --contact_groups_variant <v>` reads
`contact_groups.<v>.json` instead wherever it exists, and the plain file elsewhere. The
simulation test bed passes `sim`: `ur7e_xhand/contact_groups.sim.json` groups the XHand's
thumb against its four fingers there, while production retargeting keeps it pooled.

---

## `pairs/<source>__<target>.json` — a fixed correspondence for one pair (optional)

`contact_groups.json` names one embodiment's regions and lets the optimiser choose
which source region each target region takes. Between two **hands** the intended
pairing is known (thumb to thumb), and the cheapest one need not be it, so a pair
file states it instead:

```json
{"correspondence": [
  {"name": "thumb",        "source": ["dex3_right_hand_thumb_2_link"],
                           "target": ["xhand_right_hand_thumb_rota_link2"]},
  {"name": "index_middle", "source": ["dex3_right_hand_index_1_link"],
                           "target": ["xhand_right_hand_index_rota_link2", "xhand_right_hand_mid_link2"]},
  {"name": "ring_little",  "source": ["dex3_right_hand_middle_1_link"],
                           "target": ["xhand_right_hand_ring_link2", "xhand_right_hand_pinky_link2"]}]}
```

Entry k's source links are matched with its target links and nothing is searched; the
file replaces both embodiments' `contact_groups.json` for that pair only
(`--no_contact_groups` still forces pooling). It also fixes the frame-0 IK's roll: the
end-effector rotation term otherwise accepts either sign of the canonical spread axis
(right for a parallel gripper, whose jaws swap under a 180 deg roll), which for
`xarm7_dex3-1 -> ur7e_xhand` put the XHand's thumb on the opposite side of the
Dex3-1's on all three tasks' first frames. With a pair file the target's canonical
frame is oriented so the declared groups sit on the same sides (thumbs together) and
the roll freedom is off.

`xarm7_dex3-1__ur7e_xhand.json` and its reverse, `ur7e_xhand__xarm7_dex3-1.json`, are the
ones shipped (used by the simulation test bed, [`docs/sim.md`](../../docs/sim.md)). Which Dex3-1 finger
takes the XHand's index + middle follows the geometry of the two right hands: along
the spread axis approach x (fingers -> thumb), XHand index +11.0, middle +4.1, ring
-3.4, little -11.7 mm; Dex3-1 index +23.8, middle -23.8 mm.
