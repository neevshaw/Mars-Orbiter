# Mars Orbiter

A pygame gravity game where you fire a satellite's thrusters to correct it into a circular mapping orbit around Mars, plus a Deep Q-Network (DQN) agent trained to play the game on its own.

The base game is adapted from the Mars Orbiter project in Lee Vaughan's *Real-World Python*.

## The game

Your satellite starts in an off-target orbit. Use the thrusters to reach a circular orbit:

- Altitude between 80 and 120 miles
- Eccentricity below 0.05
- Don't run out of fuel or drop into the atmosphere (68 miles)

Once you're in orbit, your score is shown and you can hold **M** to map Mars' soil moisture. The score is based on fuel left, altitude, and how fast you got there.

### Controls

| Key | Action |
|---|---|
| Arrow keys | Fire thrusters (change Dx / Dy) |
| Space | Clear the orbit path |
| M | Map soil moisture (once in orbit) |
| A | Toggle AI mode (when AI is enabled) |
| R | Restart |
| P | Pause |
| H | Help |
| S | Sound on/off |
| F / Esc | Toggle full screen |

### Running it

Requires Python with `pygame` and `numpy`. AI mode also needs `tensorflow`.

Human-only:

```bash
python __init__.py
```

With AI mode available (press **A** in game to let the agent fly):

```bash
python -c "from __init__ import play_MarsOrbiter; play_MarsOrbiter(start_ai=False)"
```

Pass `start_ai=True` to start with the AI already flying. The game loads the trained model from `mars_orbiter_dqn.keras`.

## Training the AI

The `training/` folder contains the reinforcement learning side of the project.

- `Orbiter.py`: a headless copy of the game physics with a reward function, used as the training environment
- `TrainOrbiter.py`: Double DQN training loop (TensorFlow) with experience replay and a target network
- `TestModelPos.py` / `TestModelNeg.py`: watch a trained model play the game, starting with the satellite moving right (+Dx) or left (-Dx)
- `environment.yml`: conda environment (Python 3.12, TensorFlow with GPU support)

The agent sees 7 normalized features (position relative to Mars, velocity, eccentricity, altitude, and fuel) and picks one of 5 actions: coast or fire one of the four thrusters. The model is trained for one starting direction; for the other direction the game mirrors the state horizontally and swaps the left/right thrusters.

### Setup and training

```bash
conda env create -f training/environment.yml
conda activate mars-orbiter-tf
cd training
python TrainOrbiter.py
```

Run the scripts from inside `training/`. `TrainOrbiter.py` resumes from `checkpoints/mars_orbiter_dqn_tf_posdx.keras` and saves the best model to `checkpoints/mars_orbiter_best_dqn_tf.keras`. Checkpoints are not committed to the repo.

## Project layout

```
__init__.py              Game with AI mode
mars_orbiter_dqn.keras   Trained model used by the game
assets/                  Images and sound
training/                Training environment, training script, and model test scripts
```
