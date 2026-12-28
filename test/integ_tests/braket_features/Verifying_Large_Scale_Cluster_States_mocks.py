import numpy as np


def pre_run_inject(mock_utils):
    import boto3

    def no_aws(*args, **kwargs):
        raise AssertionError("This notebook should run without AWS")

    boto3.Session = no_aws


def post_run(tb):
    names = ("ideal", "half_angle", "missing", "angles", "sweep")
    ideal, half_angle, missing, angles, sweep = (
        np.array(tb.value(f"{name}.tolist()")) for name in names
    )
    assert tb.value("device.name") == "PrismQSimulator"
    assert ideal.shape == half_angle.shape == missing.shape == (100,)
    assert sweep.shape == (21, 100)

    # At 4096 shots, an estimate is off by more than 0.11 with probability below 1e-10.
    ends = [47, 48]
    np.testing.assert_array_equal(ideal, 1)
    np.testing.assert_allclose(half_angle[ends], 0.5, atol=0.11)
    np.testing.assert_allclose(missing[ends], 0, atol=0.11)
    for i in ends:
        np.testing.assert_allclose(sweep[:, i], np.sin(angles / 2) ** 2, atol=0.11)
    for values in (half_angle, missing, sweep):
        np.testing.assert_array_equal(np.delete(values, ends, axis=-1), 1)

    assert tb.value("[locate_fault(e, shots) for e in cases.values()]") == [None, 47, 47]

    noisy_healthy, noisy_faulty = (
        np.array(tb.value(f"{name}.tolist()")) for name in ("noisy_healthy", "noisy_faulty")
    )
    # Exact values for the seeded error rates, with readout errors included.
    np.testing.assert_allclose(np.median(noisy_healthy), 0.905, atol=0.02)
    np.testing.assert_allclose(noisy_faulty[ends], [0.444, 0.455], atol=0.11)
    assert tb.value("locate_outlier(noisy_healthy, shots) is None")
    assert tb.value("locate_outlier(noisy_faulty, shots)") == 47
