# FallGuard Annotation Guide

The FallGuard posture model (`models/FallGuard_YOLOv8Pose.pt`) misses some
people lying on the floor — for example someone lying head-first towards the
camera, seen from above. It cannot learn them from automatic labels, because
the automatic labels come from a model that does not see them either. These
people have to be labelled by hand.

## 1. Collect footage

- Record from the **same cameras** the system runs on, at the normal mounting.
- Stage lying positions in every direction: head towards / away from the
  camera, on the side, face down, partly behind furniture, far from the
  camera, in dark and light clothing, in daylight and at night.
- Also record normal activity (walking, sitting, crouching, picking things
  up) — the model must keep telling these apart.
- **Never use videos from the evaluation sets** (`eval/labels/**`, the CCTV
  benchmark). The tool refuses them: training on the test set would make the
  regression suite report better accuracy than the system really has.
- Footage of people stays off Git: keep it and the exported frames under
  `dataset/` (ignored) or another private location.

## 2. Export frames with pre-labels

```bash
python3 scripts/fallguard_data.py export \
  --videos-dir /path/to/training_videos \
  --out-dir dataset/fallguard_annot \
  --sample-fps 1
```

Writes `dataset/fallguard_annot/images/*.jpg` and
`dataset/fallguard_annot/annotations.json` (COCO Keypoints). Every person found
is pre-labelled. People found **only on a rotated copy of the frame** are the
ones the current models miss; they are marked `check_first: true` and default
to `laying`.

## 3. Correct the labels (CVAT or Label Studio)

Import the images and `annotations.json` as **COCO Keypoints**, then for every
image:

| Rule | Detail |
|---|---|
| Every person gets a box | Including people far away and partly hidden. Add boxes the pre-labels missed. |
| Box covers the whole visible body | Tight around what you can see; do not guess hidden parts. |
| Class | `laying` — torso on the floor (whatever the direction). `sitting` — on a seat, the floor or stairs with the torso up, including crouching. `standing` — on the feet, walking, bending over. |
| Lying on furniture | A person lying on a bench, sofa or bed is still `laying`; the fall logic handles furniture separately. |
| Keypoints | Optional. Fix obviously wrong ones if quick; otherwise delete them (set invisible). A box with a correct class is what matters most. |
| Remove | Boxes on things that are not people (bags, chairs, reflections). |
| Unsure | Skip the image rather than guess. |

Start with the boxes marked `check_first` — they are the reason this exists.
Export the corrected project again as **COCO Keypoints**.

## 4. Build the training set

```bash
python3 scripts/fallguard_data.py build \
  --coco /path/to/corrected_annotations.json \
  --images-dir dataset/fallguard_annot/images \
  --out-dir dataset/fallguard_pose
```

The train/validation split is **by video**, so near-identical frames of one
clip never end up on both sides. The tool warns while there are fewer than
200 `laying` examples.

## 5. Train and verify

```bash
python3 scripts/prepare_and_train_fallguard.py train \
  --data dataset/fallguard_pose/fallguard_pose.yaml \
  --base-weights models/FallGuard_YOLOv8Pose.pt \
  --export-to models/FallGuard_YOLOv8Pose_candidate.pt
```

Then point `general.fall_pose_model` at the candidate and run the regression
suite (`eval/README.md`). Adopt the new weights only if the suite shows no
regression. Note: today a FallGuard detection is used only to label a person
the pose model already found; if the candidate finds lying people the pose
model misses, the pipeline must also be changed to add those detections.
