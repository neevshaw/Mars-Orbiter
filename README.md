# Mars Orbiter

A pygame gravity game where you fire a satellite's thrusters to correct it into a circular mapping orbit around Mars, plus a Deep Q-Network (DQN) agent trained to play the game on its own.

The base game is adapted from the Mars Orbiter project in Lee Vaughan's *Real-World Python*.

## The game

Your satellite starts in an off-target orbit. Use the thrusters to reach a circular orbit:

- Altitude between 80 and 120 miles
- Eccentricity below 0.05
- Don't run out of fuel or drop into the atmosphere (68 miles)

Once you're in orbit, your score is shown and you can hold **M** to map Mars' soil moisture. The score is based on fuel left, altitude, and how fast you got there.

### Changes I made

 - More accurate eccentricity calculations
 - Scoring system
 - Radio blackout zone
 - Atmospheric drag
 - Pausing + help screen
 - Trained a rudimentary reinforcement learning model with a standard DQN approach and implemented a majority of training environment and code
    - After getting subpar results, I did use an LLM to refine the hyperparameters and model (now implemented using a Double DQN approach) in order to improve the model performance
