from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT.parent / 'Impact-Balance Archive 2026-11-23' / 'runs' / 'balance_ppo'

SEED = 1
REWARD = 'damped'
WORKERS = 4
ROLLOUT_STEPS = 512
CURRICULUM_STEPS = 491_520
LATE_LR_HALF_LIFE_STEPS = 50_000
MIN_EPISODES = 1_000
LIVE_VIEW = False

PLAYBACK_RUN = None  # Set a run folder name to inspect a specific policy.


def selected_run():
    if PLAYBACK_RUN:
        return RUNS / PLAYBACK_RUN
    models = sorted(RUNS.glob('*/final_model.zip'))
    if not models:
        raise FileNotFoundError(f'Train a policy first, or select a saved run under {RUNS}')
    return models[-1].parent
