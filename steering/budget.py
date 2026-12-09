"""Policy-query instrumentation and per-planning-call hard budgets."""
class BudgetExceeded(RuntimeError): pass

class CountedPolicy:
    def __init__(self, policy):
        self.policy=policy; self.calls=0; self.limit=None
    @property
    def activation_dim(self): return self.policy.activation_dim
    def action(self, obs, prompt, delta=None):
        if self.limit is not None and self.calls>=self.limit:
            raise BudgetExceeded('Planning policy-query budget exhausted')
        self.calls+=1
        return self.policy.action(obs,prompt,delta)
