class TrainForwardMixin:
    """The training forward pass of an adapter, through DDP when there is one.

    ``self.model`` always stays the raw module: checkpoints, EMA, validation,
    export and chachak inference all depend on its unprefixed state_dict keys.
    Under DDP the trainer sets ``forward_module`` to the DDP wrapper around each
    ``training_step`` call only (gradients must go through the wrapper to be
    synchronized); validation and prediction keep calling ``self.model``.
    """

    forward_module = None

    def _train_forward(self, *args, **kwargs):
        module = self.forward_module if self.forward_module is not None else self.model
        return module(*args, **kwargs)
