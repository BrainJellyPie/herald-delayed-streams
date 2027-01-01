"""Synthetic streams (MOA generators) for the choice of the hyperparameters. Usage: python make_dev.py <out_dir>"""
import sys, os, numpy as np
from capymoa.stream.drift import DriftStream, AbruptDrift, GradualDrift
import capymoa.stream.generator as G

OUT = sys.argv[1]
N = 30000


def dump(name, stream, n=N):
    X, y = [], []
    for i in range(n):
        inst = stream.next_instance()
        X.append(np.asarray(inst.x, dtype=np.float64)); y.append(inst.y_index)
    X = np.array(X); y = np.array(y)
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=X.astype(np.float32), y=y.astype(np.int32))
    c = np.bincount(y)
    print(name, X.shape, 'C=', len(c), 'maj=%.3f' % (c.max() / len(y)), flush=True)


dump('dev_rbf', G.RandomRBFGeneratorDrift(model_random_seed=3, instance_random_seed=3, number_of_classes=5,
                                          number_of_attributes=10, number_of_centroids=40,
                                          number_of_drifting_centroids=20, magnitude_of_change=0.0005))
dump('dev_agr', DriftStream(stream=[G.AgrawalGenerator(instance_random_seed=5, classification_function=1),
                                    AbruptDrift(position=6000),
                                    G.AgrawalGenerator(instance_random_seed=6, classification_function=3),
                                    AbruptDrift(position=12000),
                                    G.AgrawalGenerator(instance_random_seed=7, classification_function=7),
                                    AbruptDrift(position=18000),
                                    G.AgrawalGenerator(instance_random_seed=8, classification_function=1),
                                    AbruptDrift(position=24000),
                                    G.AgrawalGenerator(instance_random_seed=9, classification_function=3)]))
dump('dev_led', DriftStream(stream=[G.LEDGeneratorDrift(instance_random_seed=11, number_of_attributes_with_drift=1),
                                    GradualDrift(position=10000, width=2000),
                                    G.LEDGeneratorDrift(instance_random_seed=12, number_of_attributes_with_drift=5),
                                    GradualDrift(position=20000, width=2000),
                                    G.LEDGeneratorDrift(instance_random_seed=13, number_of_attributes_with_drift=3)]))
dump('dev_hyp', G.HyperPlaneClassification(instance_random_seed=17, number_of_classes=3, number_of_attributes=10,
                                           number_of_drifting_attributes=5, magnitude_of_change=0.001,
                                           noise_percentage=5))
