import argparse
import os
import pickle

import imageio.v2 as imageio
import numpy as np
import torch

from agent.qvpo import QVPO
from agent.replay_memory import DiffusionMemory, ReplayMemory
from env_utils_v4 import make_env, reset_env, seed_action_space, step_env


def read_parser():
    parser = argparse.ArgumentParser(description="Record a QVPO v4 policy rollout to MP4")
    parser.add_argument("--env_name", default="HalfCheetah-v4",
                        help="MuJoCo environment name (default: HalfCheetah-v4)")
    parser.add_argument("--seed", type=int, default=0, metavar="N",
                        help="random seed (default: 0)")
    parser.add_argument("--num_steps", type=int, default=1000000, metavar="N",
                        help="placeholder for agent construction")
    parser.add_argument("--batch_size", type=int, default=256, metavar="N",
                        help="placeholder for agent construction")
    parser.add_argument("--gamma", type=float, default=0.99, metavar="G",
                        help="discount factor for reward")
    parser.add_argument("--tau", type=float, default=0.005, metavar="G",
                        help="target smoothing coefficient")
    parser.add_argument("--update_actor_target_every", type=int, default=1, metavar="N",
                        help="update actor target per iteration")
    parser.add_argument("--policy_type", type=str, default="Diffusion", metavar="S",
                        help="Diffusion, VAE or MLP")
    parser.add_argument("--beta_schedule", type=str, default="cosine", metavar="S",
                        help="linear, cosine or vp")
    parser.add_argument("--n_timesteps", type=int, default=20, metavar="N",
                        help="diffusion timesteps")
    parser.add_argument("--diffusion_lr", type=float, default=0.0001, metavar="G",
                        help="diffusion learning rate")
    parser.add_argument("--critic_lr", type=float, default=0.0003, metavar="G",
                        help="critic learning rate")
    parser.add_argument("--action_lr", type=float, default=0.03, metavar="G",
                        help="action learning rate")
    parser.add_argument("--noise_ratio", type=float, default=1.0, metavar="G",
                        help="noise ratio")
    parser.add_argument("--action_gradient_steps", type=int, default=20, metavar="N",
                        help="action gradient steps")
    parser.add_argument("--ratio", type=float, default=0.1, metavar="G",
                        help="action grad norm ratio")
    parser.add_argument("--ac_grad_norm", type=float, default=2.0, metavar="G",
                        help="actor and critic grad norm")
    parser.add_argument("--cuda", default="cuda:0",
                        help="run on CUDA (default: cuda:0)")
    parser.add_argument("--alpha_mean", type=float, default=0.001, metavar="G",
                        help="running mean update weight")
    parser.add_argument("--alpha_std", type=float, default=0.001, metavar="G",
                        help="running std update weight")
    parser.add_argument("--beta", type=float, default=1.0, metavar="G",
                        help="expQ weight")
    parser.add_argument("--weighted", action="store_true", help="weighted training")
    parser.add_argument("--aug", action="store_true", help="augmentation")
    parser.add_argument("--train_sample", type=int, default=64, metavar="N",
                        help="train sample")
    parser.add_argument("--chosen", type=int, default=1, metavar="N",
                        help="chosen actions")
    parser.add_argument("--q_neg", type=float, default=0.0, metavar="G",
                        help="q_neg")
    parser.add_argument("--behavior_sample", type=int, default=4, metavar="N",
                        help="behavior_sample")
    parser.add_argument("--target_sample", type=int, default=4, metavar="N",
                        help="target_sample")
    parser.add_argument("--eval_sample", type=int, default=32, metavar="N",
                        help="eval_sample")
    parser.add_argument("--deterministic", action="store_true", help="deterministic mode")
    parser.add_argument("--q_transform", type=str, default="qadv", metavar="S",
                        help="q_transform")
    parser.add_argument("--gradient", action="store_true", help="aug gradient")
    parser.add_argument("--policy_freq", type=int, default=1, metavar="N",
                        help="policy_freq")
    parser.add_argument("--cut", type=float, default=1.0, metavar="G",
                        help="cut")
    parser.add_argument("--times", type=int, default=1, metavar="N",
                        help="times")
    parser.add_argument("--epsilon", type=float, default=0.0, metavar="G",
                        help="epsilon")
    parser.add_argument("--entropy_alpha", type=float, default=0.02, metavar="G",
                        help="entropy_alpha")

    parser.add_argument("--id", default=None, help="run folder id inside results_v4")
    parser.add_argument("--run_dir", default=None, help="direct path to the run folder")
    parser.add_argument("--checkpoint_id", default="best",
                        help="checkpoint suffix, e.g. 'best' loads actor_best.pth")
    parser.add_argument("--results_dir", default="./results_v4",
                        help="directory that contains saved sidecar runs")
    parser.add_argument("--max_steps", type=int, default=2000,
                        help="max environment steps to record")
    parser.add_argument("--fps", type=int, default=30,
                        help="video fps")
    parser.add_argument("--output", default=None,
                        help="optional explicit output mp4 path")
    return parser.parse_args()


def resolve_run_dir(args):
    if args.run_dir is not None:
        return args.run_dir
    if args.id is None:
        raise ValueError("Pass either --run_dir or --id.")
    return os.path.join(args.results_dir, f"qvpo_{args.env_name}", args.id)


def load_saved_config(args, run_dir):
    config_path = os.path.join(run_dir, "config.pkl")
    if not os.path.exists(config_path):
        return args

    with open(config_path, "rb") as handle:
        saved_args = pickle.load(handle)

    saved_args.cuda = args.cuda
    saved_args.id = args.id
    saved_args.run_dir = run_dir
    saved_args.results_dir = args.results_dir
    saved_args.checkpoint_id = args.checkpoint_id
    saved_args.max_steps = args.max_steps
    saved_args.fps = args.fps
    saved_args.output = args.output
    return saved_args


def build_agent(args, env, device):
    initial_state, _ = reset_env(env, seed=args.seed)
    state_size = int(np.prod(np.asarray(initial_state).shape))
    action_size = int(np.prod(env.action_space.shape))
    print(action_size)

    memory_size = 1e6
    memory = ReplayMemory(state_size, action_size, memory_size, device)
    diffusion_memory = DiffusionMemory(state_size, action_size, memory_size, device)
    agent = QVPO(args, state_size, env.action_space, memory, diffusion_memory, device)
    return agent


def render_frame(env):
    frame = env.render()
    if isinstance(frame, list):
        if not frame:
            return None
        frame = frame[-1]
    return frame


def main(args):
    run_dir = resolve_run_dir(args)
    args = load_saved_config(args, run_dir)

    device = torch.device(args.cuda)
    env = make_env(args.env_name, render_mode="rgb_array")
    reset_env(env, seed=args.seed)
    seed_action_space(env, args.seed)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    agent = build_agent(args, env, device)
    agent.load_model(run_dir, id=args.checkpoint_id)

    state, _ = reset_env(env)
    frames = []
    episode_reward = 0.0
    episode_length = 0
    done = False

    first_frame = render_frame(env)
    if first_frame is not None:
        frames.append(first_frame)

    while not done and episode_length < args.max_steps:
        action = agent.sample_action(state, eval=True)
        next_state, reward, done, _, _, _ = step_env(env, action)
        episode_reward += reward
        episode_length += 1
        state = next_state

        frame = render_frame(env)
        if frame is not None:
            frames.append(frame)

    env.close()

    if not frames:
        raise RuntimeError("No video frames were captured. Check that rgb_array rendering is supported.")

    output_path = args.output or os.path.join(run_dir, f"{args.env_name}_{args.checkpoint_id}.mp4")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    imageio.mimsave(output_path, frames, fps=args.fps)

    print("-" * 60)
    print(f"Saved video to {output_path}")
    print(f"Episode return: {episode_reward:.2f}")
    print(f"Episode length: {episode_length}")
    print("-" * 60)


if __name__ == "__main__":
    parsed_args = read_parser()
    if parsed_args.target_sample == -1:
        parsed_args.target_sample = parsed_args.behavior_sample
    main(parsed_args)
