class HRIPOMDPEnv:
    def reset(self, seed=None, profile="easy_clear_cues"):
        return {"task_progress": 0}, {"profile": profile, "seed": seed}

    def step(self, action):
        return {"task_progress": 0, "previous_action": str(action)}, [0.0, 0.0, 0.0, 0.0], 0.0, False, {}
