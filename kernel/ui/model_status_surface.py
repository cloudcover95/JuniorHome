# SPDX-License-Identifier: MIT
"""Candidate /api/model/status aggregator (stage133, unapplied).
Single model-status surface: overlay121 + jepa_pipe128 + portal track
+ brain_4b budget + local probe. weights_absent first-class; no silent
fallback; model_pull=False train=False hard."""
FLAGS = {"mint": False, "socket": False, "fetch": False, "model_pull": False,
         "ue5_launch": False, "ml_kem": False, "train": False}
STATES = ("absent", "fixture", "mounted", "mounted_unloaded", "rejected")

def model_status(overlay_state="absent", jepa_state="absent",
                 portal_track="C", local_probe="absent"):
    assert overlay_state in STATES and jepa_state in STATES
    return {"protocol": "goldend-osai-omega/1", "rate": 0.05,
            "bind": "127.0.0.1", "flags": FLAGS,
            "overlay": {"state": overlay_state,
                        "weights_absent": overlay_state == "absent"},
            "jepa_pipe": {"state": jepa_state, "lambda": 0.5,
                          "abstain": jepa_state == "absent"},
            "portal": {"track": portal_track,
                       "fallback_labelled": portal_track == "C"},
            "local_model_probe": local_probe,
            "silent_fallback": False}

if __name__ == "__main__":
    import json; print(json.dumps(model_status(), sort_keys=True))
