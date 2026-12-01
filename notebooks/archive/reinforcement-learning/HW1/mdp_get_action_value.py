def get_action_value(mdp, state_values, state, action, gamma):
    """ Computes Q(s,a) as in formula above """

    # YOUR CODE HERE
    val = 0
    for new_state, p in mdp.get_next_states(state, action).items():
        val += p * (mdp.get_reward(state, action, new_state) + gamma * state_values[new_state])
    return val
