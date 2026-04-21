import argparse
import subprocess
import sys


DEFAULT_ENVS = [
    "Hopper-v4",
    "Walker2d-v4",
    "Humanoid-v4",
    "Ant-v4",
    "HalfCheetah-v4",
]


def read_parser():
    parser = argparse.ArgumentParser(description="Run QVPO sidecar v4 training on multiple MuJoCo tasks")
    parser.add_argument(
        "--envs",
        nargs="+",
        default=DEFAULT_ENVS,
        help="List of MuJoCo environments to run sequentially",
    )
    return parser.parse_known_args()


if __name__ == "__main__":
    args, passthrough = read_parser()

    for env_name in args.envs:
        command = [sys.executable, "main_v4.py", "--env_name", env_name, *passthrough]
        print(f"\n=== Running {' '.join(command)} ===\n")
        subprocess.run(command, check=True)
