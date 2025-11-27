import os
os.environ["JAX_DISABLE_JIT"] = "1"   # turn off JIT so prints are immediate

import jax
import jax.numpy as jnp

from gymnax_exchange.jaxen.marl_env import MARLEnv
from gymnax_exchange.jaxob.jaxob_config import MultiAgentConfig

def main():
    key = jax.random.PRNGKey(0)

    # 1) Build same MultiAgentConfig as in training
    #    (adjust number_of_agents_per_type / world_config overrides as needed)
    ma_cfg = MultiAgentConfig(
        number_of_agents_per_type=[1, 1]  # [MM, EXE] – match your training config
    )
    env = MARLEnv(key, ma_cfg)
    params = env.default_params  # env params used in reset/step

    # 2) Reset env
    key, sub = jax.random.split(key)
    obs, state = env.reset(sub, params)
    print("After reset:")
    print("  obs tree structure:",
          jax.tree.map(lambda x: x.shape if hasattr(x, "shape") else type(x), obs))

    # 3) Inspect some state to see the book / inventory
    print("\nInitial MM inventory:", state.agent_states[0].inventory)
    print("Initial MM bid depth sum:",
          jnp.sum(state.world_state.bid_raw_orders[:, 1]))
    print("Initial MM ask depth sum:",
          jnp.sum(state.world_state.ask_raw_orders[:, 1]))

    # 4) Build a “do nothing”  with the *correct* shape
    #    action_space takes NO params in this codebase
    action_spaces = env.action_space()  # usually a list/tuple: [MM_space, EXE_space]

    # If MARLEnv returns a single space, wrap in a list for uniform handling
    if not isinstance(action_spaces, (list, tuple)):
        action_spaces = [action_spaces]

    # Sample one action to infer shape, then make a zero-action of same shape
    key, *subkeys = jax.random.split(key, len(action_spaces) + 1)
    zero_actions = []
    for sp, sk in zip(action_spaces, subkeys):
        sample = sp.sample(sk)  # gymnax space: sample(key)
        zero_actions.append(jnp.zeros_like(sample))

    # If you only want MM to act and EXE to be no-op, this is already fine,
    # since the EXE action is zero as well.
    action = zero_actions  # list/tuple matching env.action_space()

    print("\nZero-action tree structure:",
          jax.tree.map(lambda x: x.shape if hasattr(x, "shape") else type(x), action))
        

    # 5) Step the env once
    key, sub = jax.random.split(key)
    next_obs, next_state, reward, done, info = env.step(sub, state, action, params)

    print("\nAfter one step:")
    print("  reward:", reward)
    print("  done:", done)

    # 6) Check MM book state again to see if orders are persistent
    mm_state = next_state.agent_states[0]
    print("\nMM inventory after step:", mm_state.inventory)
    print("MM bid depth sum after step:",
          jnp.sum(next_state.world_state.bid_raw_orders[:, 1]))
    print("MM ask depth sum after step:",
          jnp.sum(next_state.world_state.ask_raw_orders[:, 1]))

    # Optional: check a few price levels
    print("\nMM bid prices (first 5 levels):", next_state.world_state.bid_raw_orders[:5, 0])
    print("MM ask prices (first 5 levels):", next_state.world_state.ask_raw_orders[:5, 0])


if __name__ == "__main__":
    main()
