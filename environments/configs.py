from attrdict import AttrDict

SEIR_1k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/email-1k.npz",
    "N"                 : 1133,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 6,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : False,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_7k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/lastfm_7k_27k.npz",
    "N"                 : 7624,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 38,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : False,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_19k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/AstroPh_19k_198k.npz",
    "N"                 : 18772,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 94,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : False,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_33k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/email-33k-180k.npz",
    "N"                 : 33696,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 169,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : False,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_82k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/Slashdot_82k_583k.npz",
    "N"                 : 82168,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 410,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_168k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/twitch-168k-6M.npz",
    "N"                 : 168114,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 841,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})



SEIR_190k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/tech-190k-607k.npz",
    "N"                 : 190194,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 955,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_196k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/loc-gowalla-196k.npz",
    "N"                 : 196591,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 983,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_317k = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/dblp-317k-1M.npz",
    "N"                 : 317080,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 1585,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

SEIR_1M = AttrDict({
    "name"              : "SEIR",
    "id"                : 0,
    "n_actions"         : 8,
    "g_file"            : "environments/graphs/youtube-1M-3M.npz",
    "N"                 : 1134890,
    "episode_length"    : 500,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 5674,
    "reset_method"      : "normal",
    "weighting"         : 0.2,
    "use_gpu"           : True,
    "use_private"       : False,
    "mechanism"         : None,
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})