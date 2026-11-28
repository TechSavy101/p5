# The A5 training scene

The training course, `a5_train`, and the map for the race: the three racing
windows from Project 3 and the unknown window, in the net, registered to the
Vicon frame and stored in it. Load it with `SceneBundle.load("scene")`;
`manifest.json` lists its files.

| file | what it is |
|---|---|
| `a5_train_cleaned_splat.splat` | the Gaussian splat: what the camera sees |
| `a5_train_esdf.npy` | distance field: clearance in metres at any point; scores collisions |
| `a5_train_flight_pc.ply` | the same geometry as a point cloud, for plots |
| `gates.json` | the windows' openings, in the order they are flown out |
| `course.json` | the race as scored: the windows, the run back and the finish line (`tools/make_course.py`) |
| `task.json` | the start, Vicon metres |
| `policy_contract.json` | the scene's camera; `make_contract.py` builds yours from it |
| `vicon_transform.json` | Vicon metres → splat units: here only a scale |
| `anchors.json` | the floor markers the registration was fitted to |
| `dataparser_transforms.json` | the capture's own guess at its scale |
| `capture_transforms.json`, `nerfstudio_config.yml` | the capture's cameras and training config, for the GPU renderer |

The racing windows climb: their openings are centred 0.71, 1.00 and 1.30 m
above the floor. The unknown window is a 1.01 × 1.51 m panel with one hole the
drone fits through and a few smaller ones it does not; its opening in
`gates.json` is the largest rectangle that fits inside the big hole,
0.54 × 0.35 m.

The registration is accurate to 23 mm RMS over six floor markers. `check()`
reports one warning: the capture's own guess at its scale
(`dataparser_transforms.json`) is 3.7% off the scale measured against Vicon.
This scene uses the measured scale, so nothing needs fixing.
