from ml_genn.callbacks import Callback


class LRDecay(Callback):
    """Step decay: multiply the learning rate by `factor` every `every` epochs."""
    def __init__(self, compiled_network, alpha0=1e-3, factor=0.5, every=400, verbose=True):
        self._optimisers = [o for o, _ in compiled_network.optimisers]
        self.alpha0 = alpha0
        self.factor = factor
        self.every = every
        self.verbose = verbose


        

    def on_epoch_begin(self, state, epoch):
        alpha = self.alpha0 * self.factor ** (epoch // self.every)
        for o in self._optimisers:
            o.alpha = alpha
        if self.verbose and epoch % self.every == 0:
            print(f"epoch {epoch}: learning rate {alpha:.2e}")