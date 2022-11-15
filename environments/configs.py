from attrdict import AttrDict

env_100_w0 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/watts_strogatz_N_100_5_01.npz",
    "N"                 : 100,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 5,
    "reset_method"      : "normal",
    "weighting"         : 0.0
})

env_100_w05 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/watts_strogatz_N_100_5_01.npz",
    "N"                 : 100,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 5,
    "reset_method"      : "normal",
    "weighting"         : 0.5
})

env_1k_w0 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/email-1k.npz",
    "N"                 : 1133,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 6,
    "reset_method"      : "normal",
    "weighting"         : 0.0
})

env_1k_w05 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/email-1k.npz",
    "N"                 : 1133,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 6,
    "reset_method"      : "normal",
    "weighting"         : 0.5
})

env_33k_w0 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/email-33k-180k.npz",
    "N"                 : 33696,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 169,
    "reset_method"      : "normal",
    "weighting"         : 0.0
})

env_33k_w05 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/email-33k-180k.npz",
    "N"                 : 33696,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 169,
    "reset_method"      : "normal",
    "weighting"         : 0.5
})

env_196k_w0 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/tech-190k-607k.npz",
    "N"                 : 190914,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 955,
    "reset_method"      : "normal",
    "weighting"         : 0.0
})

env_196k_w05 = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/tech-190k-607k.npz",
    "N"                 : 190194,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 955,
    "reset_method"      : "normal",
    "weighting"         : 0.5
})