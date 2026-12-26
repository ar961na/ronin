# Reproduce and continue on another host

This branch holds code, public results, and the development experiment drivers. The companion `ronin-public-resume-assets.tar.gz` holds public-run model and Adam checkpoints and the two cached validation exports. Keep that archive with the Git branch or Git bundle for checkpoint-based continuation. Neither archive needs access to prior private project directories. Obtain the sensor recordings directly from the [official RoNIN deposit](https://doi.org/10.20383/102.0543).

## Set up

From a clean checkout, use Python 3.9 for the recorded macOS arm64 environment. On other platforms install matching core package versions where available and record any differences. Results can vary slightly across PyTorch builds and hardware.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements-macos-arm64-py39.txt
python extensions/prepare_public_data.py --download
```

Preparation verifies the upstream archive checksums. The training split omits the unavailable recording `a007_3`. The stage runner can train from scratch with a new output directory. Reserve the unseen evaluation until the recipe is frozen.

```sh
CUDA_VISIBLE_DEVICES="" RONIN_THREADS=2 python extensions/run_public_course.py --output runs/public_benchmark
```

## Restore development checkpoints and validation exports

Work in a disposable checkout for reruns, since the experiment drivers write to the same restored run paths.

```sh
cp -R reproduction/workspace/. .
tar -xzf /path/to/ronin-public-resume-assets.tar.gz
shasum -a 256 -c reproduction/ASSET_SHA256SUMS
```

The `runs/public_full` checkpoints are local public-data training outputs. Only load checkpoint files from a trusted copy of this handoff. The assets include the selected course and velocity checkpoints, saved A/B arms, the upstream epoch-0 checkpoint and the cached validation predictions. They exclude the downloadable dataset and uncompleted in-memory epochs.

## Reproduce the reported validation experiments

```sh
MPLBACKEND=Agg python -B runs/motion_mask_ab/code/extensions/test_mask_ab.py
MPLBACKEND=Agg python -B runs/motion_mask_ab/code/extensions/mask_ab.py
MPLBACKEND=Agg python -B runs/fused_frame_ab/code/extensions/mask_ab.py
MPLBACKEND=Agg python -B runs/fused_frame_ab/code/extensions/fused_diagnostic.py
PYTHONPATH=source:runs/public_full/review python -B runs/public_full/review/course-reset-probe.py
```

The fused-frame experiment starts from the corrected-mask arm after epoch 2. Compare reproduced metrics with `reproduction/results`. These scripts use the public train and validation files only. Source snapshots bundled with the experiment drivers preserve the implementation used for each probe.

To rebuild the 16-recording checkpoint comparison, use [recorded stage commands](reproduction/results/public_validation/commands.json) as the reference. The validation driver expects its isolated source tree at `runs/public_full/review/resume-probe` and a fresh `runs/public_validation` output directory. Use a disposable checkout and copy the root `source`, `extensions`, and `config` trees into that isolated directory before running the driver. Its protocol pins checkpoint hashes. The archived results and validation cache let you inspect the current evidence without rerunning training.

## Continue the upstream baseline

The recorded upstream training source is commit `805b7f0`. Restore it from this repository's history before running the baseline driver.

```sh
mkdir -p runs/upstream_resnet_comparison/upstream
git archive 805b7f0 | tar -xf - -C runs/upstream_resnet_comparison/upstream
python -B runs/upstream_resnet_comparison/run.py
```

That driver retrains the upstream baseline from scratch. To continue from the saved one-epoch checkpoint, use the training command recorded under `reproduction/results/upstream_resnet_comparison` as a reference and set the input paths for the new host. The stock resume implementation restores Adam and weights but repeats the stored epoch index and resets scheduler and validation-selection state. A continuation that starts at index 1 must explicitly correct those semantics and retain the prior validation winner. Record the change and run the export and scoring stages with the selected checkpoint. The same resume caveat applies to the paused course trainer. A restart is not a byte-identical replay of the interrupted process.

See [REPORT.md](REPORT.md) for verified results and [TO-DO.md](TO-DO.md) for open decisions.
