from transformers import TrainerCallback

from .mask import Mask


class AnnealingCallback(TrainerCallback):
    
    def __init__(
        self,
        lambda_init: float,
        lambda_end: float,
        tau_init: float,
        tau_end: float,
        num_steps: int,
    ):
        super().__init__()
        
        self.lambda_init = lambda_init
        self.lambda_end = lambda_end

        self.tau_init = tau_init
        self.tau_end = tau_end
        
        self.num_steps = num_steps

    def on_step_end(self, args, state, control, **kwargs):        
        r = state.global_step / self.num_steps
        
        tau = self.tau_init * (self.tau_end / self.tau_init) ** r
        tau = max(tau, self.tau_end)
        
        lambd = self.lambda_init * (self.lambda_end / self.lambda_init) ** r
        lambd = max(lambd, self.lambda_end)

        Mask.lambd = lambd
        Mask.tau = tau
