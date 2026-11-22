"""Train a Deep Q-Network (DQN) agent to play Mars Orbiter using the headless Orbiter environment."""

from __future__ import annotations

import os
import time
import random
from dataclasses import dataclass
from collections import deque

import numpy as np
import tensorflow as tf

import Orbiter as orb


def _configure_tensorflow() -> str:
    """Configure TF memory growth if GPUs are available and return device string."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        # Avoid TF pre-allocating all VRAM.
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
        return "/GPU:0"
    return "/CPU:0"


STATE_SIZE = 7
NUM_ACTIONS = 5

# Long-horizon task -> higher gamma.
GAMMA = 0.998

LR = 2e-4
BATCH_SIZE = 128
REPLAY_CAPACITY = 200_000
WARMUP_STEPS = 5_000

TARGET_UPDATE_EVERY = 100  # hard update (copy weights)
TRAIN_EVERY = 1

MAX_EPISODE_STEPS = 650  # training-side cutoff
NUM_EPISODES = 50_000

EPS_START = 0.1
EPS_END = 0.1
EPS_DECAY_STEPS = 50_000  # linear decay over environment steps

MODEL_DIR = "checkpoints"
MODEL_PATH = os.path.join(MODEL_DIR, "mars_orbiter_best_dqn_tf.keras")



@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float
    sp: np.ndarray
    done: float


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buf)

    def push(self, tr: Transition) -> None:
        self.buf.append(tr)

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s = np.stack([b.s for b in batch]).astype(np.float32)
        a = np.array([b.a for b in batch], dtype=np.int32)
        r = np.array([b.r for b in batch], dtype=np.float32)
        sp = np.stack([b.sp for b in batch]).astype(np.float32)
        done = np.array([b.done for b in batch], dtype=np.float32)
        return s, a, r, sp, done



def preprocess_state(raw_state: np.ndarray) -> np.ndarray:
    """Normalize the raw Orbiter state [x, dx, y, dy, eccentricity, distance, fuel, radio]."""

    x, dx, y, dy, ecc, dist, fuel, radio = raw_state

    # Relative position to Mars (fixed at 400,320)
    rx = (x - 400.0) / 400.0
    ry = (y - 320.0) / 320.0

    vx = dx / 10.0
    vy = dy / 10.0

    e = float(ecc)

    d = (dist - 100.0) / 100.0

    f = fuel / 100.0

    return np.array([-rx, -vx, ry, vy, e, d, f], dtype=np.float32), radio


def scale_reward(r: float) -> float:
    """Scale raw reward (can be very large) to keep Q-values stable."""
    return 2*float(np.tanh(r / 600.0))



def build_q_network(state_size: int, num_actions: int) -> tf.keras.Model:
    inp = tf.keras.layers.Input(shape=(state_size,), dtype=tf.float32)
    x = tf.keras.layers.Dense(256, activation="relu")(inp)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    out = tf.keras.layers.Dense(num_actions, activation=None)(x)
    return tf.keras.Model(inputs=inp, outputs=out)


@tf.function
def train_step(q_net, target_net, optimizer, states, actions, rewards, next_states, dones):
    """One gradient update for DQN (with Double-DQN targets)."""

    # Double DQN: action selection from q_net, evaluation from target_net
    next_q = q_net(next_states)
    next_actions = tf.argmax(next_q, axis=1, output_type=tf.int32)

    next_target_q = target_net(next_states)
    batch_idx = tf.range(tf.shape(next_actions)[0], dtype=tf.int32)
    gather_idx = tf.stack([batch_idx, next_actions], axis=1)
    next_q_sa = tf.gather_nd(next_target_q, gather_idx)

    y = rewards + (1.0 - dones) * GAMMA * next_q_sa

    with tf.GradientTape() as tape:
        q = q_net(states)
        gather_idx2 = tf.stack([batch_idx, actions], axis=1)
        q_sa = tf.gather_nd(q, gather_idx2)
        loss = tf.reduce_mean(tf.keras.losses.Huber()(y, q_sa))

    grads = tape.gradient(loss, q_net.trainable_variables)
    optimizer.apply_gradients(zip(grads, q_net.trainable_variables))
    return loss



def epsilon_by_step(step: int) -> float:
    if step >= EPS_DECAY_STEPS:
        return EPS_END
    frac = step / float(EPS_DECAY_STEPS)
    return EPS_START + frac * (EPS_END - EPS_START)


def biased_random_action(p_no_thrust: float = 0.9) -> int:
    """Random action biased toward 0 (no thrust), since thrusting triggers the slow eccentricity calculation."""
    if random.random() < p_no_thrust:
        return 0
    return random.choice([1, 2, 3, 4])


def select_action(q_net: tf.keras.Model, state: np.ndarray, eps: float) -> int:
    if random.random() < eps:
        return biased_random_action()
    q = q_net(state[None, :], training=False).numpy()[0]
    return int(np.argmax(q))



def main() -> None:
    device = _configure_tensorflow()
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPUs detected: {tf.config.list_physical_devices('GPU')}")
    print(f"Using device: {device}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    env = orb.Orbiter()
    replay = ReplayBuffer(REPLAY_CAPACITY)
    CKPT = "./checkpoints/mars_orbiter_dqn_tf_posdx.keras"
    with tf.device(device):
        print("Resuming from", CKPT)
        old_model = tf.keras.models.load_model(CKPT, compile=False)
        q_net = old_model
        target_net = build_q_network(STATE_SIZE, NUM_ACTIONS)
        target_net.set_weights(q_net.get_weights())
        optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

    total_steps = 0
    best_ep_return = -1e9
    start_time = time.time()
    best_ep_section = -1e9
    try:
        for ep in range(1, NUM_EPISODES + 1):
            raw_s = env.reset()
            s, radio = preprocess_state(raw_s)

            ep_return_raw = 0.0
            ep_return_scaled = 0.0
            ep_len = 0
            done = False

            while not done and ep_len < MAX_EPISODE_STEPS:
                eps = epsilon_by_step(total_steps)
                a = select_action(q_net, s, eps)
                if a==1:
                    a=2
                elif a==2:
                    a=1

                raw_sp, r_raw, done_env = env.step(a)
                sp, radio = preprocess_state(raw_sp)
                # Training-side cutoff only
                done = bool(done_env)
                if ep_len + 1 >= MAX_EPISODE_STEPS:
                    done = True

                r_scaled = scale_reward(float(r_raw))

                replay.push(Transition(s=s, a=a, r=r_scaled, sp=sp, done=float(done)))

                s = sp
                ep_len += 1
                total_steps += 1
                ep_return_raw += float(r_raw)
                ep_return_scaled += float(r_scaled)

                # Learn
                if len(replay) >= WARMUP_STEPS and (total_steps % TRAIN_EVERY == 0):
                    bs, ba, br, bsp, bd = replay.sample(BATCH_SIZE)
                    with tf.device(device):
                        _ = train_step(
                            q_net,
                            target_net,
                            optimizer,
                            tf.convert_to_tensor(bs),
                            tf.convert_to_tensor(ba),
                            tf.convert_to_tensor(br),
                            tf.convert_to_tensor(bsp),
                            tf.convert_to_tensor(bd),
                        )

                # Target update
                if total_steps % TARGET_UPDATE_EVERY == 0:
                    target_net.set_weights(q_net.get_weights())

            # Save best model so far
            if ep_return_raw > best_ep_return:
                best_ep_return = ep_return_raw
                q_net.save(MODEL_PATH, overwrite=True)
            if ep_return_raw > best_ep_section:
                best_ep_section = ep_return_raw

            # Print progress
            if ep % 10 == 0 or ep == 1:
                elapsed = time.time() - start_time
                sps = total_steps / max(elapsed, 1e-6)
                print(
                    f"Ep {ep:6d} | steps {total_steps:9d} | len {ep_len:5d} | "
                    f"local_best {best_ep_section:9.1f} | eps {epsilon_by_step(total_steps):.3f} | "
                    f"best {best_ep_return:9.1f} | {sps:7.1f} steps/s"
                )
                best_ep_section = -1e9
    except KeyboardInterrupt:
        q_net.save(MODEL_PATH, overwrite=True)


if __name__ == "__main__":
    main()
