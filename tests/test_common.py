import inspect

import numpy as np


def test_readonly_and_immutability(estimator_cls):
    rng = np.random.default_rng(42)
    x = rng.uniform(0.1, 5.0, size=(100, 5))
    n_samples = len(x)

    estimator_type = getattr(estimator_cls, "_estimator_type", None)
    match estimator_type:
        case "classifier":
            y = rng.integers(0, 5, size=n_samples)
        case "regressor":
            y = rng.standard_normal(size=n_samples)
        case "clusterer":
            y = rng.integers(0, 5, size=n_samples)
        case _:
            y = None

    sw = rng.uniform(0.0, 1.5, size=n_samples)

    x_orig = x.copy()
    y_orig = y.copy() if y is not None else None
    sw_orig = sw.copy()

    # make inputs strictly read-only
    x.flags.writeable = False
    if y is not None:
        y.flags.writeable = False
    sw.flags.writeable = False

    est = estimator_cls()
    fit_params = inspect.signature(est.fit).parameters

    fit_kwargs = {}
    if "y" in fit_params:
        fit_kwargs["y"] = y
    if "sample_weight" in fit_params:
        fit_kwargs["sample_weight"] = sw

    est.fit(x, **fit_kwargs)

    for method_name in (
        "predict",
        "predict_proba",
        "predict_log_proba",
        "predict_joint_log_proba",
        "transform",
    ):
        if hasattr(est, method_name):
            getattr(est, method_name)(x)

    if hasattr(est, "score"):
        score_params = inspect.signature(est.score).parameters
        score_kwargs = {}
        if "y" in score_params:
            score_kwargs["y"] = y
        if "sample_weight" in score_params:
            score_kwargs["sample_weight"] = sw

        est.score(x, **score_kwargs)

    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_array_equal(sw, sw_orig)
    if y is not None:
        np.testing.assert_array_equal(y, y_orig)
