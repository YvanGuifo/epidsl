"""Tests for D38 — contact network backend (NetworkBackend)."""

from __future__ import annotations

import numpy as np

from epidsl.checks import check
from epidsl.ir import SimulationConfig
from epidsl.parser import parse

# ---------------------------------------------------------------------------
# Reference models
# ---------------------------------------------------------------------------

_SIR_WATTS = """
model SIR {
    semantics: [Network]
    compartment S = 990, I = 10, R = 0
    rate beta  = 0.3   [1/contact/day]
    rate gamma = 0.1   [1/day]
    network watts_strogatz(k=6, rewire=0.1)
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_SIR_ERDOS = """
model SIR {
    semantics: [Network]
    compartment S = 490, I = 10, R = 0
    rate beta  = 0.5   [1/contact/day]
    rate gamma = 0.1   [1/day]
    network erdos_renyi(p=0.01)
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_SIR_BARABASI = """
model SIR {
    semantics: [Network]
    compartment S = 490, I = 10, R = 0
    rate beta  = 0.5   [1/contact/day]
    rate gamma = 0.1   [1/day]
    network barabasi_albert(m=3)
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_SIR_COMPLETE = """
model SIR {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta  = 0.003 [1/contact/day]
    rate gamma = 0.1   [1/day]
    network complete()
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_NO_NETWORK = """
model SIR {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta  = 0.003 [1/contact/day]
    rate gamma = 0.1   [1/day]
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_CONTACTS_WRONG_ARITY = """
model M {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta = 0.003 [1/contact/day]
    network complete()
    flow S -> I : beta * contacts(I, S)
}
"""

_CONTACTS_ZERO_ARG = """
model M {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta = 0.003 [1/contact/day]
    network complete()
    flow S -> I : beta * contacts()
}
"""

_SIR_TWO_LAYERS = """
model SIR {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta  = 0.3   [1/contact/day]
    rate gamma = 0.1   [1/day]
    network home: watts_strogatz(k=4, rewire=0.1)
    network work: erdos_renyi(p=0.05)
    flow S -> I : beta * contacts(I)
    flow I -> R : gamma
}
"""

_SIR_LAYER_REF = """
model SIR {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta_home = 0.2 [1/contact/day]
    rate beta_work = 0.4 [1/contact/day]
    rate gamma     = 0.1 [1/day]
    network home: watts_strogatz(k=4, rewire=0.1)
    network work: erdos_renyi(p=0.05)
    flow S -> I : beta_home * contacts(I, home) + beta_work * contacts(I, work)
    flow I -> R : gamma
}
"""

_CONTACTS_UNDECLARED_LAYER = """
model M {
    semantics: [Network]
    compartment S = 90, I = 10, R = 0
    rate beta = 0.003 [1/contact/day]
    network home: complete()
    flow S -> I : beta * contacts(I, nonexistent)
}
"""


# ---------------------------------------------------------------------------
# 1. Parsing and IR
# ---------------------------------------------------------------------------


def test_network_parses_watts() -> None:
    """A model with network watts_strogatz must parse without error."""
    (m,) = parse(_SIR_WATTS)
    assert m.network is not None
    assert m.network.generator == "watts_strogatz"


def test_network_parses_erdos() -> None:
    (m,) = parse(_SIR_ERDOS)
    assert m.network is not None
    assert m.network.generator == "erdos_renyi"


def test_network_parses_barabasi() -> None:
    (m,) = parse(_SIR_BARABASI)
    assert m.network is not None
    assert m.network.generator == "barabasi_albert"


def test_network_parses_complete() -> None:
    (m,) = parse(_SIR_COMPLETE)
    assert m.network is not None
    assert m.network.generator == "complete"


def test_network_params_stored() -> None:
    """Network parameters must be stored in NetworkDecl.params."""
    (m,) = parse(_SIR_WATTS)
    params = dict(m.network.params)  # type: ignore[union-attr]
    assert abs(params["k"] - 6.0) < 1e-9
    assert abs(params["rewire"] - 0.1) < 1e-9


# ---------------------------------------------------------------------------
# 2. Static checks
# ---------------------------------------------------------------------------


def test_network_no_check_error_watts() -> None:
    (m,) = parse(_SIR_WATTS)
    errors = [d for d in check(m) if d.severity.value == "error"]
    assert errors == [], errors


def test_network_missing_declaration_raises() -> None:
    """semantics: [Network] without a network clause must be an error."""
    (m,) = parse(_NO_NETWORK)
    diags = check(m)
    codes = [d.code for d in diags if d.severity.value == "error"]
    assert "C-N1" in codes


def test_contacts_zero_arg_c_n2() -> None:
    """contacts() with zero arguments must raise C-N2."""
    (m,) = parse(_CONTACTS_ZERO_ARG)
    diags = check(m)
    codes = [d.code for d in diags if d.severity.value == "error"]
    assert "C-N2" in codes


def test_contacts_wrong_arity_raises() -> None:
    """contacts(I, S) where S is not a declared layer name must raise C-N3 (not C-N2)."""
    (m,) = parse(_CONTACTS_WRONG_ARITY)
    diags = check(m)
    codes = [d.code for d in diags if d.severity.value == "error"]
    assert "C-N3" in codes
    assert "C-N2" not in codes


# ---------------------------------------------------------------------------
# 3. NetworkBackend — basic runs
# ---------------------------------------------------------------------------


def test_network_backend_runs_watts() -> None:
    """NetworkBackend must simulate a watts_strogatz model without error."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_WATTS)
    cfg = SimulationConfig(t_end=20.0, n_points=21, seed=42)
    result = NetworkBackend().run(m, cfg)
    assert len(result.t) == 21
    assert "S" in result.y and "I" in result.y and "R" in result.y


def test_network_population_conserved() -> None:
    """Total N must be conserved throughout the simulation."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_WATTS)
    cfg = SimulationConfig(t_end=20.0, n_points=21, seed=42)
    result = NetworkBackend().run(m, cfg)
    total = result.y["S"] + result.y["I"] + result.y["R"]
    N = sum(c.initial for c in m.compartments)
    assert np.allclose(total, N, atol=0), f"population not conserved: {total}"


def test_network_values_non_negative() -> None:
    """Compartment counts must be non-negative integers throughout."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_WATTS)
    cfg = SimulationConfig(t_end=30.0, n_points=31, seed=7)
    result = NetworkBackend().run(m, cfg)
    for name, series in result.y.items():
        assert np.all(series >= 0), f"{name} went negative"


def test_network_seed_reproducible() -> None:
    """Same seed must give identical trajectories."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_ERDOS)
    cfg = SimulationConfig(t_end=20.0, n_points=11, seed=99)
    r1 = NetworkBackend().run(m, cfg)
    r2 = NetworkBackend().run(m, cfg)
    assert np.array_equal(r1.y["I"], r2.y["I"])


def test_network_different_seeds_differ() -> None:
    """Different seeds must (almost certainly) give different trajectories."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_WATTS)
    cfg1 = SimulationConfig(t_end=20.0, n_points=11, seed=1)
    cfg2 = SimulationConfig(t_end=20.0, n_points=11, seed=2)
    r1 = NetworkBackend().run(m, cfg1)
    r2 = NetworkBackend().run(m, cfg2)
    assert not np.array_equal(r1.y["I"], r2.y["I"])


def test_network_complete_matches_mass_action_tendency() -> None:
    """On a complete graph, the network model must show epidemic growth."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_COMPLETE)
    cfg = SimulationConfig(t_end=10.0, n_points=11, seed=42)
    result = NetworkBackend().run(m, cfg)
    # epidemic should grow: peak I > initial I
    assert max(result.y["I"]) > 10


def test_network_erdos_runs() -> None:
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_ERDOS)
    cfg = SimulationConfig(t_end=20.0, n_points=11, seed=42)
    result = NetworkBackend().run(m, cfg)
    assert len(result.t) == 11


def test_network_barabasi_runs() -> None:
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_BARABASI)
    cfg = SimulationConfig(t_end=20.0, n_points=11, seed=42)
    result = NetworkBackend().run(m, cfg)
    assert len(result.t) == 11


# ---------------------------------------------------------------------------
# D46 — CLI --method network
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# D47 — Multi-layer networks
# ---------------------------------------------------------------------------


def test_two_layers_parse() -> None:
    """A model with two named network layers must have len(model.networks) == 2."""
    (m,) = parse(_SIR_TWO_LAYERS)
    assert len(m.networks) == 2


def test_two_layers_names() -> None:
    """Named network layers must store their names correctly."""
    (m,) = parse(_SIR_TWO_LAYERS)
    names = {layer.name for layer in m.networks}
    assert names == {"home", "work"}


def test_two_layers_generators() -> None:
    """Each named layer must store its generator."""
    (m,) = parse(_SIR_TWO_LAYERS)
    by_name = {layer.name: layer.generator for layer in m.networks}
    assert by_name["home"] == "watts_strogatz"
    assert by_name["work"] == "erdos_renyi"


def test_two_layers_no_check_error() -> None:
    """A two-layer model with contacts(I) must pass all static checks."""
    (m,) = parse(_SIR_TWO_LAYERS)
    errs = [d for d in check(m) if d.severity.value == "error"]
    assert errs == [], errs


def test_layer_ref_no_check_error() -> None:
    """contacts(I, home) and contacts(I, work) with declared layers must pass checks."""
    (m,) = parse(_SIR_LAYER_REF)
    errs = [d for d in check(m) if d.severity.value == "error"]
    assert errs == [], errs


def test_contacts_undeclared_layer_c_n3() -> None:
    """contacts(I, nonexistent) where 'nonexistent' is not a layer name must raise C-N3."""
    (m,) = parse(_CONTACTS_UNDECLARED_LAYER)
    diags = check(m)
    codes = [d.code for d in diags if d.severity.value == "error"]
    assert "C-N3" in codes


def test_backward_compat_network_property() -> None:
    """model.network must return the first layer for backward compat."""
    (m,) = parse(_SIR_WATTS)
    assert m.network is not None
    assert m.network.generator == "watts_strogatz"
    assert len(m.networks) == 1


def test_two_layers_simulation_runs() -> None:
    """NetworkBackend must simulate a two-named-layer model without error."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_TWO_LAYERS)
    cfg = SimulationConfig(t_end=10.0, n_points=11, seed=42)
    result = NetworkBackend().run(m, cfg)
    assert len(result.t) == 11
    assert "S" in result.y and "I" in result.y and "R" in result.y


def test_two_layers_population_conserved() -> None:
    """Total N must be conserved with two layers."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_TWO_LAYERS)
    cfg = SimulationConfig(t_end=10.0, n_points=11, seed=42)
    result = NetworkBackend().run(m, cfg)
    total = result.y["S"] + result.y["I"] + result.y["R"]
    N = sum(c.initial for c in m.compartments)
    assert np.allclose(total, N, atol=0)


def test_layer_ref_simulation_runs() -> None:
    """contacts(I, home) + contacts(I, work) must run without error."""
    from epidsl.backends.network import NetworkBackend
    (m,) = parse(_SIR_LAYER_REF)
    cfg = SimulationConfig(t_end=5.0, n_points=6, seed=1)
    result = NetworkBackend().run(m, cfg)
    assert len(result.t) == 6


def test_cli_network_runs(tmp_path: "Path", capsys: "pytest.CaptureFixture[str]") -> None:
    """epidsl run FILE --method network doit produire un CSV avec les bons compartiments."""
    from pathlib import Path
    from epidsl.cli import main

    f = tmp_path / "sir.epidsl"
    f.write_text(_SIR_WATTS, encoding="utf-8")
    rc = main(["run", str(f), "--t-end", "5", "--method", "network", "--seed", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    header = out.splitlines()[0]
    assert "S" in header and "I" in header and "R" in header


def test_cli_network_c10_error_on_ode_model(
    tmp_path: "Path", capsys: "pytest.CaptureFixture[str]"
) -> None:
    """epidsl run FILE --method network doit rejeter un modèle sans sémantiques Network."""
    from pathlib import Path
    from epidsl.cli import main

    src = """
model SIR {
    semantics: [ODE]
    compartment S = 990, I = 10, R = 0
    rate beta  = 0.3 [1/day]
    rate gamma = 0.1 [1/day]
    flow S -> I : beta * S * I / 1000
    flow I -> R : gamma
}
"""
    f = tmp_path / "sir_ode.epidsl"
    f.write_text(src, encoding="utf-8")
    rc = main(["run", str(f), "--t-end", "5", "--method", "network"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "C10" in err
