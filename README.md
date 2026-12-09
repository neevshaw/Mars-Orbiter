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

## Training the AI

The agent was trained with reinforcement learning on a headless copy of the game physics with a reward function, using a Double DQN in TensorFlow with experience replay and a target network.

The agent sees 7 normalized features (position relative to Mars, velocity, eccentricity, altitude, and fuel) and picks one of 5 actions: coast or fire one of the four thrusters. The model is trained for one starting direction; for the other direction the game mirrors the state horizontally and swaps the left/right thrusters.
