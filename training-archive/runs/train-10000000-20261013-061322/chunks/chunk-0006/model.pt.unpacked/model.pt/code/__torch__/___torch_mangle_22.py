class Module(Module):
  __parameters__ = []
  __buffers__ = []
  lr : float
  betas : Tuple[float, float]
  eps : float
  weight_decay : float
  amsgrad : bool
