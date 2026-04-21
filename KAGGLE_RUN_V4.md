# QVPO v4 Sidecar Runner

These files are separate wrappers around the official QVPO code. The original repository files are untouched.

## Kaggle setup

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
pip install -r requirements-kaggle-v4.txt
```

## Run all requested MuJoCo v4 tasks

```bash
python run_all_mujoco_v4.py --weighted --aug --cuda cuda:0 --num_steps 1000000
```

## Quick smoke test

```bash
python run_all_mujoco_v4.py --weighted --aug --cuda cuda:0 --num_steps 50000 --eval_interval 5000
```

## Run a single environment

```bash
python main_v4.py --env_name Hopper-v4 --weighted --aug --cuda cuda:0 --num_steps 1000000
```

## Outputs

Each run writes to:

```text
results_v4/qvpo_<env_name>/<run_id>/
```

Artifacts include:

- `train_metrics.csv`
- `eval_metrics.csv`
- `eval_episode_metrics.csv`
- `train_episode_return_vs_step.png`
- `train_episode_length_vs_step.png`
- `eval_mean_return_vs_step.png`
- `eval_mean_length_vs_step.png`
- `eval_return_std_vs_step.png`
- `eval_length_std_vs_step.png`
- `actor_best.pth`
- `critic_best.pth`
- `config.pkl`

## Re-evaluate a saved checkpoint

```bash
python evaluate_v4.py --env_name Hopper-v4 --id <run_id> --cuda cuda:0
```

Or:

```bash
python evaluate_v4.py --run_dir results_v4/qvpo_Hopper-v4/<run_id> --cuda cuda:0
```

## Record a rollout video

After training, record an MP4 from the saved `best` checkpoint:

```bash
python record_video_v4.py --env_name HalfCheetah-v4 --id <run_id> --cuda cuda:0
```

Or with an explicit run folder:

```bash
python record_video_v4.py --run_dir results_v4/qvpo_HalfCheetah-v4/<run_id> --cuda cuda:0
```

This writes:

```text
results_v4/qvpo_HalfCheetah-v4/<run_id>/HalfCheetah-v4_best.mp4
```
