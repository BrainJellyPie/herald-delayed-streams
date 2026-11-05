"""HERALD hyperparameters used on all test streams (set on the synthetic development streams)."""
FINAL = dict(W_mult=1.0, kn=10, eta=50.0, tau=0.95, omega=0.5, release_P='poe', stack='ipw', ipw_floor=0.1,
             stack_W_mult=1.0, trk_tau_mult=10.0, trk_alpha=5.0, release=True, refresh=True, use_S=True)
