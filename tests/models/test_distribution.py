import numpy as np
import pandas as pd
import pytest
import scipy.stats

from pyextremes.models.distribution import Distribution


@pytest.fixture(scope="module")
def genextreme_data() -> np.ndarray:
    # Scipy fails to fit 'genextreme' to this sample without a starting point
    # when it is multiplied by 1, 2.8317, or 100
    return scipy.stats.genextreme.rvs(
        c=-0.2, loc=900, scale=400, size=100, random_state=np.random.default_rng(14)
    )


class TestDistribution:
    def test_errors(self):
        # Test bad distribution type
        with pytest.raises(TypeError, match=r"invalid type.*'distribution' argument"):
            Distribution(extremes=pd.Series([1, 2, 3]), distribution=1)

        # Test discrete distribution
        with pytest.raises(ValueError, match=r"continuous distribution"):
            Distribution(extremes=pd.Series([1, 2, 3]), distribution="poisson")

        # Test bad kwargs
        with pytest.raises(TypeError, match=r"not a valid keyword.*distribution"):
            Distribution(extremes=pd.Series([1, 2, 3]), distribution="expon", fc=0)

        # Test all parameters being fixed
        with pytest.raises(ValueError, match=r"all parameters.*fixed.*nothing to fit"):
            Distribution(
                extremes=pd.Series([1, 2, 3]),
                distribution="genextreme",
                fc=0,
                floc=0,
                fscale=1,
            )

    def test_unsupported_fit_method(self):
        with pytest.raises(ValueError, match=r"Unsupported fit method"):
            Distribution(
                extremes=pd.Series([1, 2, 3]),
                distribution="genextreme",
                fit_method="NOT_SUPPORTED",
            )

    def test_unsupported_lmoments_distribution(self):
        with pytest.raises(ValueError, match=r"Unsupported distribution for Lmoments"):
            Distribution(
                extremes=pd.Series([1, 2, 3]),
                distribution="NOT_SUPPORTED",
                fit_method="Lmoments",
            )

    @pytest.mark.parametrize(
        "distribution_input, theta, kwargs, scipy_parameters",
        [
            ("genextreme", (0.5, 10, 2), {}, (0.5, 10, 2)),
            (scipy.stats.genextreme, (0.5, 10, 2), {}, (0.5, 10, 2)),
            ("gumbel_r", (10, 2), {}, (10, 2)),
            ("genpareto", (0.5, 0, 2), {}, (0.5, 0, 2)),
            ("genpareto", (0.5, 2), {"floc": 0}, (0.5, 0, 2)),
            (
                "expon",
                (
                    0,
                    2,
                ),
                {},
                (0, 2),
            ),
            ("expon", (2,), {"floc": 0}, (0, 2)),
        ],
    )
    def test_distribution(self, distribution_input, theta, kwargs, scipy_parameters):
        if isinstance(distribution_input, scipy.stats.rv_continuous):
            scipy_distribution = distribution_input
            distribution_name = distribution_input.name
        else:
            distribution_name = distribution_input
            scipy_distribution = getattr(scipy.stats, distribution_name)
        distribution = Distribution(
            extremes=pd.Series(
                index=pd.date_range(start="2000-01-01", periods=100, freq="1h"),
                data=scipy_distribution.rvs(*scipy_parameters, size=100),
            ),
            distribution=distribution_input,
            **kwargs,
        )

        # Test '__init__' and 'fit' methods
        assert distribution.distribution.name == distribution_name
        assert distribution.distribution.badvalue == -np.inf
        if scipy_distribution.shapes is not None:
            assert (
                len(distribution.distribution_parameters)
                == len(scipy_distribution.shapes) + 2
            )
        assert len(distribution.distribution_parameters) == len(scipy_parameters)
        assert distribution.fixed_parameters == kwargs
        assert len(distribution.fixed_parameters) == len(kwargs)
        for key, value in distribution.fixed_parameters.items():
            assert key in kwargs
            assert value == kwargs[key]
        assert len(distribution.free_parameters) == (
            len(distribution.distribution_parameters) - len(kwargs)
        )
        for key in distribution.mle_parameters.keys():
            assert key in distribution.free_parameters
            assert key not in distribution._fixed_parameters
        assert len(distribution.mle_parameters) == distribution.number_of_parameters

        # Test properties
        assert distribution.name == distribution_name
        assert distribution.number_of_parameters == len(
            distribution.distribution_parameters
        ) - len(kwargs)

        # Test repr
        repr_value = str(distribution)
        assert len(repr_value.split("\n")) == 7

        # Test 'log_probability' method
        assert np.isclose(
            distribution.log_probability(theta=theta),
            sum(
                scipy_distribution.logpdf(
                    distribution.extremes.values, *scipy_parameters
                )
            ),
        )
        with pytest.raises(ValueError, match=r"invalid theta.*must have size"):
            distribution.log_probability(theta=list(range(100)))

        # Test 'get_initial_state' method
        initial_state = distribution.get_initial_state(n_walkers=1000)
        assert initial_state.shape == (1000, distribution.number_of_parameters)
        assert np.allclose(
            initial_state.mean(axis=0),
            list(distribution.mle_parameters.values()),
            atol=0.1,
        )

        # Test 'free2full_parameters' method
        theta_dict = {
            parameter: theta[i]
            for i, parameter in enumerate(distribution.free_parameters)
        }
        ffp = distribution.free2full_parameters(free_parameters=theta_dict)
        assert ffp.shape == (len(scipy_parameters),)
        assert np.allclose(ffp, scipy_parameters)

        ffp = distribution.free2full_parameters(free_parameters=theta)
        assert np.allclose(ffp, scipy_parameters)
        assert ffp.shape == (len(scipy_parameters),)

        ffp = distribution.free2full_parameters(free_parameters=[theta] * 5)
        assert ffp.shape == (
            5,
            len(scipy_parameters),
        )
        assert np.all([np.allclose(row, scipy_parameters) for row in ffp])

        if len(theta) == 1:
            ffp = distribution.free2full_parameters(free_parameters=theta[0])
            assert np.allclose(ffp, scipy_parameters)
            assert ffp.shape == (len(scipy_parameters),)

        with pytest.raises(
            ValueError,
            match=r"invalid value[\s\S]*'free_parameters' argument.*must have length",
        ):
            distribution.free2full_parameters(
                free_parameters={"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
            )

        with pytest.raises(
            ValueError,
            match=r"invalid value[\s\S]*'free_parameters' argument.*must have length",
        ):
            distribution.free2full_parameters(free_parameters=list(range(100)))

        with pytest.raises(
            ValueError,
            match=r"invalid shape.*'free_parameters' argument.*must be \(n",
        ):
            distribution.free2full_parameters(
                free_parameters=[list(range(100)), list(range(100))]
            )

        with pytest.raises(
            ValueError,
            match=r"invalid shape.*'free_parameters' argument.*must be 1D or 2D array",
        ):
            distribution.free2full_parameters(
                free_parameters=[[[1, 2, 3], [1, 2, 3]], [[1, 2, 3], [1, 2, 3]]]
            )

        # Test 'get_prop' method
        with pytest.raises(
            ValueError, match=r"invalid shape.*'x' argument.*must be 1D array"
        ):
            distribution.get_prop(
                prop="pdf", x=[[1, 2, 3], [1, 2, 3]], free_parameters=theta_dict
            )

        for prop in ["pdf", "cdf", "ppf", "isf"]:
            # Scalar x, 1D free_parameters
            assert np.isclose(
                distribution.get_prop(prop=prop, x=0.1, free_parameters=theta_dict),
                getattr(scipy_distribution, prop)(0.1, *scipy_parameters),
            )

            # 1D x, 1D free_parameters
            assert np.allclose(
                distribution.get_prop(
                    prop=prop, x=[0.1, 0.2], free_parameters=theta_dict
                ),
                getattr(scipy_distribution, prop)([0.1, 0.2], *scipy_parameters),
            )

            # Scalar x, 2D free_parameters
            assert np.allclose(
                distribution.get_prop(prop=prop, x=0.1, free_parameters=[theta, theta]),
                getattr(scipy_distribution, prop)(
                    0.1, *np.transpose([scipy_parameters, scipy_parameters])
                ),
            )

            # 2D x, 2D free_parameters
            assert np.allclose(
                distribution.get_prop(
                    prop=prop, x=[0.1, 0.2], free_parameters=[theta, theta]
                ),
                np.transpose(
                    getattr(scipy_distribution, prop)(
                        np.transpose([0.1, 0.2]),
                        *np.transpose(
                            [
                                [scipy_parameters, scipy_parameters],
                                [scipy_parameters, scipy_parameters],
                            ]
                        ),
                    )
                ),
            )

    @pytest.mark.parametrize("factor", [1, 2.8317, 100])
    def test_mle_does_not_depend_on_units(self, genextreme_data, factor):
        # Maximum likelihood found directly, starting from the true parameters
        expected = scipy.optimize.minimize(
            scipy.stats.genextreme.nnlf,
            x0=(-0.2, 900, 400),
            args=(genextreme_data,),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000},
        ).x
        parameters = Distribution(
            extremes=pd.Series(genextreme_data * factor), distribution="genextreme"
        ).mle_parameters
        assert np.isclose(parameters["c"], expected[0], atol=5e-4)
        assert np.isclose(parameters["loc"], expected[1] * factor, rtol=1e-3)
        assert np.isclose(parameters["scale"], expected[2] * factor, rtol=1e-3)

    @pytest.mark.parametrize("fixed", [{"floc": 900}, {"fscale": 400}])
    def test_mle_fixed_parameters_do_not_depend_on_units(self, genextreme_data, fixed):
        expected = Distribution(
            extremes=pd.Series(genextreme_data), distribution="genextreme", **fixed
        ).mle_parameters
        actual = Distribution(
            extremes=pd.Series(genextreme_data * 1024),
            distribution="genextreme",
            **{key: value * 1024 for key, value in fixed.items()},
        ).mle_parameters
        for key, value in expected.items():
            assert np.isclose(actual[key], value * (1 if key == "c" else 1024))

    @pytest.mark.parametrize(
        "fixed",
        [
            {"fc": 0.3},
            {"fc": -0.3},
            {"fc": 0},
            {"fscale": 0.2},
            {"fc": 0.3, "floc": 10},
            {"fc": 0.3, "fscale": 0.5},
            {"fc": -0.3, "fscale": 0.5},
            {"floc": 10, "fscale": 0.2},
        ],
    )
    def test_mle_fixed_parameters_give_finite_likelihood(self, fixed):
        data = scipy.stats.genextreme.rvs(
            0.3, loc=10, size=30, random_state=np.random.default_rng(8)
        )
        parameters = Distribution(
            extremes=pd.Series(data), distribution="genextreme", **fixed
        ).mle_parameters
        for key, value in fixed.items():
            parameters[key[1:]] = value
        theta = tuple(parameters[key] for key in ["c", "loc", "scale"])
        assert np.isfinite(scipy.stats.genextreme.nnlf(theta, data))

    def test_mle_ties_with_low_value(self):
        data = np.array(
            [10.0] * 20 + [11.83, 6.92, 10.96, 10.07, 11.32, 10.39, 11.83, 10.03]
        )
        parameters = Distribution(
            extremes=pd.Series(data), distribution="genextreme"
        ).mle_parameters
        assert np.isfinite(
            scipy.stats.genextreme.nnlf(tuple(parameters.values()), data)
        )
        assert np.allclose(list(parameters.values()), [0.390, 9.877, 0.917], atol=1e-3)

    @pytest.mark.parametrize(
        "outliers", [{0: 1000}, {0: -50}, {0: -50, 1: 70}, {0: -1000, 1: 1000}]
    )
    def test_mle_with_outliers(self, outliers):
        data = np.random.default_rng(8).gumbel(10, 1, 60)
        for index, value in outliers.items():
            data[index] = value
        parameters = Distribution(
            extremes=pd.Series(data), distribution="genextreme"
        ).mle_parameters
        actual = scipy.stats.genextreme.nnlf(tuple(parameters.values()), data)

        # Maximum likelihood found by searching from many starting points
        expected = min(
            scipy.optimize.minimize(
                scipy.stats.genextreme.nnlf,
                x0=(shape, 10, scale),
                args=(data,),
                method="Nelder-Mead",
                options={"maxiter": 2000, "maxfev": 2000},
            ).fun
            for shape in [-1, -0.5, -0.1, 0.1, 0.5]
            for scale in [1, 10, 200]
        )
        assert actual < expected + 0.1

    def test_mle_zero_iqr(self):
        data = np.array([10.0] * 20 + [8.0, 9.0, 12.0])
        parameters = Distribution(
            extremes=pd.Series(data), distribution="genextreme"
        ).mle_parameters
        assert parameters["scale"] > 0
        assert np.isfinite(
            scipy.stats.genextreme.logpdf(data, *parameters.values())
        ).all()

    @pytest.mark.parametrize(
        "distribution, rvs",
        [
            ("genpareto", lambda rng: rng.pareto(5, 60) + 10),
            ("vonmises", lambda rng: rng.vonmises(1, 4, 100)),
        ],
    )
    def test_mle_other_distributions_use_scipy_defaults(self, distribution, rvs):
        data = rvs(np.random.default_rng(1))
        parameters = Distribution(
            extremes=pd.Series(data), distribution=distribution
        ).mle_parameters
        expected = getattr(scipy.stats, distribution).fit(data)
        assert tuple(parameters.values()) == expected
