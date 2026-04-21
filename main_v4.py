import argparse
import datetime
import os

import numpy as np
import torch
from tensorboardX import SummaryWriter

from agent.qvpo import QVPO
from agent.replay_memory import DiffusionMemory, ReplayMemory
from env_utils_v4 import make_env, reset_env, seed_action_space, step_env
from logger_v4 import MetricsLogger


def read_parser():
    parser = argparse.ArgumentParser(description="QVPO v4 sidecar runner")
    parser.add_argument("--env_name", default="Hopper-v4",
                        help="MuJoCo environment name (default: Hopper-v4)")
    parser.add_argument("--seed", type=int, default=0, metavar="N",
                        help="random seed (default: 0)")
    parser.add_argument("--num_steps", type=int, default=1000000, metavar="N",
                        help="env timesteps (default: 1000000)")
    parser.add_argument("--start_steps", type=int, default=10000, metavar="N",
                        help="random action warmup steps (default: 10000)")
    parser.add_argument("--eval_interval", type=int, default=10000, metavar="N",
                        help="evaluation interval in env steps (default: 10000)")
    parser.add_argument("--eval_episodes", type=int, default=10, metavar="N",
                        help="number of evaluation episodes (default: 10)")

    parser.add_argument("--batch_size", type=int, default=256, metavar="N",
                        help="batch size (default: 256)")
    parser.add_argument("--gamma", type=float, default=0.99, metavar="G",
                        help="discount factor for reward (default: 0.99)")
    parser.add_argument("--tau", type=float, default=0.005, metavar="G",
                        help="target smoothing coefficient (default: 0.005)")
    parser.add_argument("--update_actor_target_every", type=int, default=1, metavar="N",
                        help="update actor target per iteration (default: 1)")

    parser.add_argument("--policy_type", type=str, default="Diffusion", metavar="S",
                        help="Diffusion, VAE or MLP")
    parser.add_argument("--beta_schedule", type=str, default="cosine", metavar="S",
                        help="linear, cosine or vp")
    parser.add_argument("--n_timesteps", type=int, default=20, metavar="N",
                        help="diffusion timesteps (default: 20)")
    parser.add_argument("--diffusion_lr", type=float, default=0.0001, metavar="G",
                        help="diffusion learning rate (default: 0.0001)")
    parser.add_argument("--critic_lr", type=float, default=0.0003, metavar="G",
                        help="critic learning rate (default: 0.0003)")
    parser.add_argument("--action_lr", type=float, default=0.03, metavar="G",
                        help="diffusion learning rate (default: 0.03)")
    parser.add_argument("--noise_ratio", type=float, default=1.0, metavar="G",
                        help="noise ratio in sample process (default: 1.0)")

    parser.add_argument("--action_gradient_steps", type=int, default=20, metavar="N",
                        help="action gradient steps (default: 20)")
    parser.add_argument("--ratio", type=float, default=0.1, metavar="G",
                        help="the ratio of action grad norm to action_dim (default: 0.1)")
    parser.add_argument("--ac_grad_norm", type=float, default=2.0, metavar="G",
                        help="actor and critic grad norm (default: 2.0)")

    parser.add_argument("--cuda", default="cuda:0",
                        help="run on CUDA (default: cuda:0)")
    parser.add_argument("--alpha_mean", type=float, default=0.001, metavar="G",
                        help="running mean update weight (default: 0.001)")
    parser.add_argument("--alpha_std", type=float, default=0.001, metavar="G",
                        help="running std update weight (default: 0.001)")
    parser.add_argument("--beta", type=float, default=1.0, metavar="G",
                        help="expQ weight (default: 1.0)")
    parser.add_argument("--weighted", action="store_true", help="weighted training")
    parser.add_argument("--aug", action="store_true", help="augmentation")
    parser.add_argument("--train_sample", type=int, default=64, metavar="N",
                        help="train_sample (default: 64)")
    parser.add_argument("--chosen", type=int, default=1, metavar="N",
                        help="chosen actions (default: 1)")
    parser.add_argument("--q_neg", type=float, default=0.0, metavar="G",
                        help="q_neg (default: 0.0)")
    parser.add_argument("--behavior_sample", type=int, default=4, metavar="N",
                        help="behavior_sample (default: 4)")
    parser.add_argument("--target_sample", type=int, default=4, metavar="N",
                        help="target_sample (default: behavior sample)")
    parser.add_argument("--eval_sample", type=int, default=32, metavar="N",
                        help="eval_sample (default: 32)")
    parser.add_argument("--deterministic", action="store_true", help="deterministic mode")
    parser.add_argument("--q_transform", type=str, default="qadv", metavar="S",
                        help="q_transform (default: qadv)")
    parser.add_argument("--gradient", action="store_true", help="aug gradient")
    parser.add_argument("--policy_freq", type=int, default=1, metavar="N",
                        help="policy_freq (default: 1)")
    parser.add_argument("--cut", type=float, default=1.0, metavar="G",
                        help="cut (default: 1.0)")
    parser.add_argument("--times", type=int, default=1, metavar="N",
                        help="times (default: 1)")
    parser.add_argument("--epsilon", type=float, default=0.0, metavar="G",
                        help="eps greedy (default: 0.0)")
    parser.add_argument("--entropy_alpha", type=float, default=0.02, metavar="G",
                        help="entropy_alpha (default: 0.02)")

    parser.add_argument("--results_dir", default="./results_v4",
                        help="directory for checkpoints, csvs, and plots")
    parser.add_argument("--record_dir", default="./record_v4",
                        help="directory for tensorboard summaries")
    parser.add_argument("--run_id", default=None,
                        help="optional run id")
    return parser.parse_args()


def build_run_paths(args):
    run_id = args.run_id or datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
    run_dir = os.path.join(args.results_dir, f"qvpo_{args.env_name}", run_id)
    tensorboard_dir = os.path.join(
        args.record_dir,
        args.env_name,
        f"policy_type={args.policy_type}",
        f"ratio={args.ratio}",
        f"seed={args.seed}",
        run_id,
    )
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    return run_id, run_dir, tensorboard_dir


def evaluate_policy(env, agent, steps, eval_episodes):
    returns = np.zeros((eval_episodes,), dtype=np.float32)
    lengths = np.zeros((eval_episodes,), dtype=np.int32)

    for index in range(eval_episodes):
        state, _ = reset_env(env)
        done = False
        episode_reward = 0.0
        episode_length = 0

        while not done:
            action = agent.sample_action(state, eval=True)
            next_state, reward, done, _, _, _ = step_env(env, action)
            episode_reward += reward
            episode_length += 1
            state = next_state

        returns[index] = episode_reward
        lengths[index] = episode_length

    metrics = {
        "step": steps,
        "eval_mean_return": float(np.mean(returns)),
        "eval_std_return": float(np.std(returns)),
        "eval_min_return": float(np.min(returns)),
        "eval_max_return": float(np.max(returns)),
        "eval_mean_length": float(np.mean(lengths)),
        "eval_std_length": float(np.std(lengths)),
    }
    per_episode = [
        {
            "step": steps,
            "eval_episode": episode_index + 1,
            "episode_return": float(ret),
            "episode_length": int(length),
        }
        for episode_index, (ret, length) in enumerate(zip(returns, lengths))
    ]

    print("-" * 60)
    print(
        f"Num steps: {steps:<8}  eval reward: {metrics['eval_mean_return']:<8.2f}  "
        f"eval len: {metrics['eval_mean_length']:<8.2f}"
    )
    print(
        f"return std: {metrics['eval_std_return']:<8.2f}  "
        f"length std: {metrics['eval_std_length']:<8.2f}"
    )
    print("-" * 60)
    return metrics, per_episode


def make_agent(args, env, device):
    initial_state, _ = reset_env(env, seed=args.seed)
    state_size = int(np.prod(np.asarray(initial_state).shape))
    action_size = int(np.prod(env.action_space.shape))
    print(action_size)

    memory_size = 1e6
    memory = ReplayMemory(state_size, action_size, memory_size, device)
    diffusion_memory = DiffusionMemory(state_size, action_size, memory_size, device)
    agent = QVPO(args, state_size, env.action_space, memory, diffusion_memory, device)
    return agent


def train_once(args, train_logger, eval_logger, eval_episode_logger):
    device = torch.device(args.cuda)
    writer = SummaryWriter(args.tensorboard_dir)

    env = make_env(args.env_name)
    eval_env = make_env(args.env_name)
    reset_env(env, seed=args.seed)
    reset_env(eval_env, seed=args.seed + 1000)
    seed_action_space(env, args.seed)
    seed_action_space(eval_env, args.seed + 1000)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    agent = make_agent(args, env, device)
    steps = 0
    episodes = 0
    best_result = -float("inf")

    while steps < args.num_steps:
        state, _ = reset_env(env)
        done = False
        episode_reward = 0.0
        episode_steps = 0
        episodes += 1

        while not done and steps < args.num_steps:
            if steps < args.start_steps:
                action = env.action_space.sample()
            else:
                action = agent.sample_action(state, eval=False)

            next_state, reward, done, terminated, _, _ = step_env(env, action)
            mask = 0.0 if terminated else args.gamma

            steps += 1
            episode_steps += 1
            episode_reward += reward
            agent.append_memory(state, action, reward, next_state, mask)

            if steps >= args.start_steps:
                agent.train(steps, 1, batch_size=args.batch_size, log_writer=writer)
                decay = steps / max(args.num_steps, 1) * args.entropy_alpha
                agent.entropy_alpha = min(args.entropy_alpha, max(0.002, args.entropy_alpha - decay))

            if steps % args.eval_interval == 0:
                eval_metrics, eval_rows = evaluate_policy(eval_env, agent, steps, args.eval_episodes)
                writer.add_scalar("eval/mean_return", eval_metrics["eval_mean_return"], steps)
                writer.add_scalar("eval/mean_length", eval_metrics["eval_mean_length"], steps)

                eval_logger.add(
                    best_eval_return=max(best_result, eval_metrics["eval_mean_return"]),
                    **eval_metrics,
                )
                for row in eval_rows:
                    eval_episode_logger.add(**row)

                if eval_metrics["eval_mean_return"] > best_result:
                    best_result = eval_metrics["eval_mean_return"]
                    agent.save_model(args.run_dir, id="best")

            state = next_state

        print(
            f"episode: {episodes:<4}  episode steps: {episode_steps:<5}  "
            f"reward: {episode_reward:<8.2f}"
        )
        writer.add_scalar("train/episode_return", episode_reward, steps)
        writer.add_scalar("train/episode_length", episode_steps, steps)
        train_logger.add(
            step=steps,
            episode=episodes,
            episode_return=episode_reward,
            episode_length=episode_steps,
        )

    if best_result == -float("inf"):
        agent.save_model(args.run_dir, id="best")

    writer.close()
    env.close()
    eval_env.close()


def save_artifacts(args, train_logger, eval_logger, eval_episode_logger):
    train_logger.save(args.run_dir, "train_metrics")
    eval_logger.save(args.run_dir, "eval_metrics")
    eval_episode_logger.save(args.run_dir, "eval_episode_metrics")

    train_logger.save_curve(
        args.run_dir,
        "train_episode_return_vs_step.png",
        "step",
        "episode_return",
        f"{args.env_name} Train Episode Return vs Step",
        "Episode Return",
        rolling_window=10,
    )
    train_logger.save_curve(
        args.run_dir,
        "train_episode_length_vs_step.png",
        "step",
        "episode_length",
        f"{args.env_name} Train Episode Length vs Step",
        "Episode Length",
        rolling_window=10,
    )
    eval_logger.save_curve(
        args.run_dir,
        "eval_mean_return_vs_step.png",
        "step",
        "eval_mean_return",
        f"{args.env_name} Eval Mean Return vs Step",
        "Eval Mean Return",
    )
    eval_logger.save_curve(
        args.run_dir,
        "eval_mean_length_vs_step.png",
        "step",
        "eval_mean_length",
        f"{args.env_name} Eval Mean Episode Length vs Step",
        "Eval Mean Episode Length",
    )
    eval_logger.save_curve(
        args.run_dir,
        "eval_return_std_vs_step.png",
        "step",
        "eval_std_return",
        f"{args.env_name} Eval Return Std vs Step",
        "Eval Return Std",
    )
    eval_logger.save_curve(
        args.run_dir,
        "eval_length_std_vs_step.png",
        "step",
        "eval_std_length",
        f"{args.env_name} Eval Length Std vs Step",
        "Eval Length Std",
    )


if __name__ == "__main__":
    args = read_parser()
    if args.target_sample == -1:
        args.target_sample = args.behavior_sample

    run_id, run_dir, tensorboard_dir = build_run_paths(args)
    args.run_id = run_id
    args.run_dir = run_dir
    args.tensorboard_dir = tensorboard_dir
    args.artifact_root = run_dir

    train_logger = MetricsLogger(
        name=f"{args.env_name}_train",
        keys=("step", "episode", "episode_return", "episode_length"),
        config=args,
        path=run_dir,
    )
    eval_logger = MetricsLogger(
        name=f"{args.env_name}_eval",
        keys=(
            "step",
            "eval_mean_return",
            "eval_std_return",
            "eval_min_return",
            "eval_max_return",
            "eval_mean_length",
            "eval_std_length",
            "best_eval_return",
        ),
    )
    eval_episode_logger = MetricsLogger(
        name=f"{args.env_name}_eval_episode",
        keys=("step", "eval_episode", "episode_return", "episode_length"),
    )

    for repeat_index in range(args.times):
        if args.times > 1:
            repeat_dir = os.path.join(run_dir, f"repeat_{repeat_index}")
            repeat_tb_dir = os.path.join(tensorboard_dir, f"repeat_{repeat_index}")
            os.makedirs(repeat_dir, exist_ok=True)
            os.makedirs(repeat_tb_dir, exist_ok=True)
            args.run_dir = repeat_dir
            args.tensorboard_dir = repeat_tb_dir

        train_once(args, train_logger, eval_logger, eval_episode_logger)

    args.run_dir = args.artifact_root
    save_artifacts(args, train_logger, eval_logger, eval_episode_logger)
