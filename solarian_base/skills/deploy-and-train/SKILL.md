---
name: deploy-and-train
description: Deploy a solarian project to Solarian Base, train a policy on cloud GPUs against a Base dataset, read the run's metrics and logs, and serve the checkpoint or a service on Base for the robot's skills. Use when asked to train in the cloud, train on Base, deploy a project, check how a Base training run is going, or serve a policy or service on Base.
---

# Deploy and train on Solarian Base

Everything goes through `solarian base`, from the project directory. Pass `--json`
to every call you parse: results are the API's objects, and failures print
`{"error": ..., "status": ...}` and exit 1.

## 1. Check the connection

```bash
solarian base whoami --json
```

- `Not logged in`: ask the user to run `solarian base login` (it opens a browser),
  or to set `SOLARIAN_TOKEN` and `SOLARIAN_BASE_URL`. Do not create tokens yourself.
- `project` is null: link the directory. Use the name the user gave, else the
  pyproject name: `solarian base link --project NAME --create --json`.

## 2. Pick the config and the datasets

```bash
solarian base manifest --json
```

`train_configs` lists each training file, `conf/training/<name>.yaml`, with its `trainer` and `path_keys`:
the config keys that hold file paths. A path from the author's machine does not
exist on the GPU, so each one must point at a Base dataset or at a file inside the
project. To find dataset ids, ask the user or look at the project's Datasets page
on Base; a computed dataset needs a version, `ID@vN`.

## 3. Train

```bash
solarian base train umi_pick_side_boxpool \
  --dataset task.dataset_mix.0.path=3f2a9c1e \
  --dataset task.dataset.val_dataset_path=7c41aa02 \
  training.num_epochs=2 task.samples_per_epoch=640 \
  --no-follow --json
```

- This deploys first when the code changed, so commit-worthy edits ship with it.
- `--dataset KEY=ID` is shorthand for the override `++KEY=base://datasets/ID`.
- Other arguments are Hydra overrides, exactly as for `solarian train`.
- `--gpu-type` (A100-80GB, H100, L40S, A10G, T4) and `--gpus` override the config.
- For a first try, keep steps tiny (`training.num_epochs=2 task.samples_per_epoch=640` for UMI).

The result has `id` (the job), `run` and `url`. Show the user the `url`.

Errors you can fix:

| Error | Fix |
| --- | --- |
| `names paths that are not in the deployment: KEY=...` | Add `--dataset KEY=ID` for each key listed. |
| `is computed; pick one of its versions` | Use `ID@vN`. |
| `Export NAME@vN first` | Ask the user to export that version on Base, or pick another. |
| `Deployment ... failed` | Run `solarian base deploy` without `--json` to see the build log, then fix the project's dependencies. |
| `has no train config 'NAME'` | Use a name from `train_configs`, without `conf/` or `.yaml`. |

## 4. Watch the run

```bash
solarian base runs show RUN --json      # state, summary metrics, job status, checkpoints
solarian base runs logs RUN --tail 50   # the last console lines
```

`state` goes queued, running, then finished, failed, crashed or killed. While the
job launches, `train_job.status` is `launching` and the run has no logs yet;
building the image can take several minutes the first time. Poll at most every
30 seconds. Use `runs logs -f` only when the user wants to watch.

When it ends, report `summary` (final losses) and the last checkpoint path from
`train_job.checkpoints`. On `failed` or `crashed`, read the end of the logs and
`train_job.error_message` before suggesting a fix.

## 5. Serve the checkpoint

```bash
solarian base models ls --json        # checkpoints of the project's jobs
solarian base endpoints start umi_target --checkpoint JOB --json
```

- The servable is a name from the manifest's `servables`: a conf in
  `conf/services/` or `conf/skills/` with a `server:` block. Entries with an
  `error` cannot be served until the conf is fixed; the error says how.
- `kind: policy` needs `--checkpoint JOB[:PATH]`: the job's id or the 8-character
  prefix `models ls` shows, and optionally a file (default `latest.ckpt`).
  `kind: service` (a tracker, say) takes no checkpoint.
- It deploys first when the code changed and waits until the endpoint runs; the
  first start builds an image and can take several minutes. The result has
  `url`, `url_key` and `status`.
- `--gpu-type none` serves on CPU; `--min-containers 1` keeps one warm (it costs
  GPU time while idle). By default the endpoint scales to zero after 5 minutes
  and the next call wakes it.
- Starting another endpoint for the same `url_key` replaces the old one, at the
  same URL.

The robot reaches it through its connection file,
`conf/deployment/solarian_base.yaml`, which lists every running endpoint's URL
under its `url_key` and the token they need. Ask the user to download it again
from the robot's page on Base, with **Extends** set to the robot's own
deployment (`turing`, say) and without the relay if the robot keeps its own,
then to run the robot with `-d solarian_base`. The skill confs then read the
hosted URL with no code change.

`solarian base endpoints ls --json` shows what runs; `endpoints logs ID` reads
an endpoint's server output; `endpoints stop ID` stops it. Stop endpoints you
started for a test.

## Pick the relay region

A relay runs in one of Base's regions, and the robot's link to it crosses the
internet every control tick. Measure from the robot, or a machine on its
network, not from the laptop:

```bash
solarian base ping-regions --source <site name> --json        # report, and see the suggestion
solarian base ping-regions --source <site name> --set         # also make it the project's region
```

`suggested_region` is the region with the shortest worst round trip across
every site the project has reported from. Ask before `--set` when relays are
already running: running relays keep their region, so the robot's file only
changes for relays started afterwards.

## Secrets

A config that logs to wandb as well needs the key on Base:
`solarian base env add WANDB_API_KEY` (it prompts the user; never echo secrets
into the command line yourself).
