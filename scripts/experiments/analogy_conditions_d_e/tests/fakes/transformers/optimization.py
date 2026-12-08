"""Stand-in for transformers.optimization.Adafactor, for tests only: plain gradient steps,
with a per-parameter state that has the fields the trainer's restoration checks read."""
import torch


class Adafactor:
    def __init__(self, params, lr=None, relative_step=True, scale_parameter=True, warmup_init=False):
        assert relative_step is False and scale_parameter is False and warmup_init is False
        self.params = list(params)
        self.param_groups = [{"lr": lr}]
        self.state = {}

    def step(self):
        lr = self.param_groups[0]["lr"]
        for p in self.params:
            st = self.state.setdefault(p, {"step": 0, "exp_avg_sq": torch.Tensor([0.0] * len(p.data))})
            st["step"] += 1
            st["exp_avg_sq"] = torch.Tensor([a + g * g for a, g in zip(st["exp_avg_sq"].data, p.grad)])
            p.data = [w - 200.0 * lr * g for w, g in zip(p.data, p.grad)]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = [0.0] * len(p.data)

    def state_dict(self):
        return {"state": {i: {"step": self.state[p]["step"], "exp_avg_sq": list(self.state[p]["exp_avg_sq"].data)}
                          for i, p in enumerate(self.params) if p in self.state},
                "param_groups": [dict(g) for g in self.param_groups]}

    def load_state_dict(self, state):
        self.state = {self.params[i]: {"step": s["step"], "exp_avg_sq": torch.Tensor(list(s["exp_avg_sq"]))}
                      for i, s in state["state"].items()}
        self.param_groups = [dict(g) for g in state["param_groups"]]
