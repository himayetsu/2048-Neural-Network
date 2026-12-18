class Module(Module):
  __parameters__ = []
  __buffers__ = []
  step : int
  exp_avg : Tensor
  exp_avg_sq : Tensor
