"""file"""
import time
import gymnasium as gym
import numpy as np
from pathlib import Path

env = gym.make("InvertedPendulum-v5")

target_transitions = 10000

try:
    transitions = []
    episode = 0
    while len(transitions) < target_transitions:

        observation, info = env.reset()
        step_count = 0

        while len(transitions) < target_transitions:
            action = env.action_space.sample()

            # stores the current observation for collection. 4 digits
            state = observation.copy()

            # env.step(action) executes a thrust, returns the result of that.
            # each represents 1 digit.
            observation, reward, terminated, truncated, info = env.step(action)

            transitions.append({
                "state": state,
                "action": action.copy(),
                "next_state": observation.copy(),
                "episode_id": episode,
                "terminated": terminated,
                "truncated": truncated,
            })

            if len(transitions) % 1000 == 0:
                print(f"Collected {len(transitions)}/{target_transitions} transitions")

            if terminated or truncated:
                episode += 1
                break

    print("Number of transitions: ", len(transitions))
    print("First Transition: ", transitions[0])
    print("Last Transition: ", transitions[-1])

    # transition is currently a dictionary.
    # Convert the collected records into stacks
    states = np.stack([item["state"] for item in transitions])
    actions = np.stack([item["action"] for item in transitions])
    next_states = np.stack([item["next_state"] for item in transitions])

    # array is used because these variables contain one int only.
    episode_ids = np.array([item["episode_id"] for item in transitions])
    terminated_flags = np.array([item["terminated"] for item in transitions])
    truncated_flags = np.array([item["truncated"] for item in transitions])

    # Save the dataset next to this script.
    output_path = Path(__file__).resolve().parent / "pendulum_data.npz"

    # compress the 6 arrays into a file
    np.savez_compressed(
        output_path,
        states=states,
        actions=actions,
        next_states=next_states,
        episode_ids=episode_ids,
        terminated_flags=terminated_flags,
        truncated_flags=truncated_flags,
    )

    print("Saved dataset to: ", output_path)

    # Reload the dataset and check its shapes and values.
    with np.load(output_path) as data:
        print("States shape: ", data["states"].shape)
        print("Actions shape: ", data["actions"].shape)
        print("Next States shape: ", data["next_states"].shape)

        assert np.array_equal(data["states"], states)
        assert np.array_equal(data["actions"], actions)
        assert np.array_equal(data["next_states"], next_states)

finally:
    env.close()
