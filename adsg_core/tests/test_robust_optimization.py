import pytest
import numpy as np
import openturns as ot
from typing import *
from adsg_core.graph.adsg_basic import *
from adsg_core.graph.adsg_nodes import *
from adsg_core.optimization.evaluator import *
from adsg_core.optimization.graph_processor import *
from sb_arch_opt.uncertainty import *


def _dsg_with_parameters(n, par_nodes):
    dsg = BasicDSG()
    dsg.add_edges([(n[0], par_node) for par_node in par_nodes])
    return dsg.set_start_nodes({n[0]})


def _evaluator(dsg, uq_method=None, n_evaluations=5, seed=0) -> DSGEvaluator:
    class _StochasticEvaluator(DSGEvaluator):
        def _evaluate(self, dsg: DSGType, metric_nodes: List[MetricNode]) -> Dict[MetricNode, float]:
            raise NotImplementedError

    return _StochasticEvaluator(dsg, uq_method=uq_method or MonteCarlo(n_evaluations, seed=seed))


def _dsg_with_branch_parameters(n, common, only_a, only_b):
    dsg = BasicDSG()
    dsg.add_edges([(n[0], common), (n[1], only_a), (n[2], only_b)])
    dsg.add_selection_choice('C1', n[0], [n[1], n[2]])
    return dsg.set_start_nodes({n[0]})


def _adaptive(n_evaluations=30, **kwargs) -> AdaptivePolynomialChaos:
    return AdaptivePolynomialChaos(n_evaluations=n_evaluations, seed=0, **kwargs)


class BeamStochasticEvaluator(DSGEvaluator):
    """Pick a material and a thickness for a beam under an uncertain load.

    material: steel (stiff, heavy) or alu; t: continuous thickness. The stiffness parameter is branch-local, so
    an instance never carries all parameters.
    """

    stiffness = {'steel': 210., 'alu': 70.}
    density = {'steel': 7.8, 'alu': 2.7}

    def __init__(self, uq_method=None, stress_ref=None, **kwargs):
        self.seen_loads = []

        self.par_load = InputParameterNode('load', ot.Normal(100., 20.))
        self.par_rho = InputParameterNode('rho_factor', 1.5)  # deterministic
        self.par_e = {'steel': InputParameterNode('E_steel', ot.Normal(210., 10.)),
                      'alu': InputParameterNode('E_alu', ot.Normal(70., 10.))}

        self.mass_node = MetricNode('mass', direction=-1, type_=MetricType.OBJECTIVE)
        self.deflection_node = MetricNode('deflection', direction=-1, type_=MetricType.OBJECTIVE)
        self.capacity_node = MetricNode('capacity', direction=1, type_=MetricType.OBJECTIVE)  # maximized

        self.stress_ref = stress_ref
        self.stress_node = None
        if stress_ref is not None:
            self.stress_node = MetricNode('stress', direction=-1, ref=stress_ref, type_=MetricType.CONSTRAINT)

        self.material_nodes = {}
        uq_method = uq_method if uq_method is not None else MonteCarlo(20, seed=0)
        super().__init__(self._build_dsg(), uq_method=uq_method, **kwargs)

    def _build_dsg(self):
        dsg = BasicDSG()
        beam = NamedNode('beam')
        dsg.add_edges([(beam, self.mass_node), (beam, self.deflection_node), (beam, self.capacity_node),
                       (beam, self.par_load), (beam, self.par_rho),
                       (beam, DesignVariableNode('t', bounds=(1., 5.)))])

        for name in ['steel', 'alu']:
            material_node = NamedNode(name)
            self.material_nodes[name] = material_node
            dsg.add_edge(material_node, self.par_e[name])

        if self.stress_node is not None:
            dsg.add_edge(beam, self.stress_node)

        dsg.add_selection_choice('material', beam, [self.material_nodes['steel'], self.material_nodes['alu']])
        return dsg.set_start_nodes({beam})

    def _material(self, dsg: DSGType) -> str:
        for name, material_node in self.material_nodes.items():
            if material_node in dsg.graph.nodes:
                return name
        raise RuntimeError('No material selected!')

    @staticmethod
    def _thickness(dsg: DSGType) -> float:
        for des_var_node, value in dsg.des_var_values.items():
            if des_var_node.name == 't':
                return value
        raise RuntimeError('No thickness!')

    def _evaluate(self, dsg: DSGType, metric_nodes: List[MetricNode]) -> Dict[MetricNode, float]:
        material = self._material(dsg)
        thickness = self._thickness(dsg)
        load = dsg.inp_param_value(self.par_load)
        e_modulus = dsg.inp_param_value(self.par_e[material])
        rho_factor = dsg.inp_param_value(self.par_rho)
        self.seen_loads.append(load)

        values = {}

        for metric_node in metric_nodes:
            if metric_node.name == 'mass':
                values[metric_node] = self.density[material]*thickness*rho_factor
            elif metric_node.name == 'deflection':
                values[metric_node] = load / (e_modulus*thickness**3)
            elif metric_node.name == 'capacity':
                values[metric_node] = e_modulus*thickness**2 / load
            elif metric_node.name == 'stress':
                values[metric_node] = load / thickness**2

        return values


@pytest.fixture
def beam():
    return BeamStochasticEvaluator()


@pytest.fixture
def constrained_beam():
    return BeamStochasticEvaluator(stress_ref=60.)


def test_input_parameter_node(n):
    stochastic = InputParameterNode('E', ot.Normal(10., 2.))
    deterministic = InputParameterNode('rho', 1.225)

    assert stochastic.name == 'E'
    assert stochastic.idx is None
    assert stochastic.is_stochastic
    assert not deterministic.is_stochastic
    assert deterministic.value == 1.225

    assert str(stochastic) == 'INP[E]'
    assert stochastic.str_context() == 'INP[E]'

    # Only a distribution makes a parameter stochastic; any other value is a fixed number
    assert InputParameterNode('h', ot.Uniform(0., 1.)).is_stochastic
    assert not InputParameterNode('n_blades', 3).is_stochastic
    assert repr(stochastic)
    assert stochastic.get_export_color()
    assert 'E = ' in stochastic.get_export_title()

    # Nodes are identity-based, so two parameters with the same name are still different nodes
    assert InputParameterNode('E', ot.Normal(10., 2.)) != stochastic


def test_set_get_input_parameter_value(n):
    par_a = InputParameterNode('A', ot.Normal(0., 1.))
    par_b = InputParameterNode('B', 2.5)
    dsg = _dsg_with_parameters(n, [par_a, par_b])

    assert dsg.feasible
    assert set(dsg.inp_param_nodes) == {par_a, par_b}
    assert dsg.inp_param_value(par_a) is None  # nothing assigned on the graph yet

    dist = ot.Normal(5., 1.)
    dsg.set_inp_param_value(par_a, dist)
    assert dsg.inp_param_value(par_a) is dist

    values = dsg.inp_param_values
    values[par_a] = 99.
    assert dsg.inp_param_value(par_a) is dist  # the mapping is a copy

    assert dsg.copy().inp_param_value(par_a) is dist  # and survives derivation

    dsg.reset_inp_param_values()
    assert dsg.inp_param_values == {}


def test_parameter_values_isolated_between_instances(n):
    par_a = InputParameterNode('A', ot.Normal(0., 1.))
    dsg = BasicDSG()
    dsg.add_edges([(n[0], par_a)])
    dsg.add_selection_choice('C1', n[0], [n[1], n[2]])
    processor = GraphProcessor(dsg.set_start_nodes({n[0]}))

    graph_a, _, _ = processor.get_graph([0])
    graph_b, _, _ = processor.get_graph([1])
    graph_a.set_inp_param_value(par_a, 1.)
    graph_b.set_inp_param_value(par_a, 2.)

    assert graph_a.inp_param_value(par_a) == 1.
    assert graph_b.inp_param_value(par_a) == 2.
    assert processor.graph.inp_param_value(par_a) is None  # template untouched


def test_parameters_are_not_design_variables(n):
    par_a = InputParameterNode('A', ot.Normal(0., 1.))
    dv_node = DesignVariableNode('DV', bounds=(0., 1.))

    dsg = BasicDSG()
    dsg.add_edges([(n[0], par_a), (n[0], dv_node)])
    dsg.add_selection_choice('C1', n[0], [n[1], n[2]])
    processor = GraphProcessor(dsg.set_start_nodes({n[0]}))

    assert [dv.name for dv in processor.des_vars] == ['C1', 'DV']
    assert all(dv.node is not par_a for dv in processor.des_vars)
    assert par_a not in processor.design_variable_nodes


def test_param_space_holds_only_stochastic_parameters(n):
    stochastic = InputParameterNode('u', ot.Normal(0., 1.))
    deterministic = InputParameterNode('rho', 1.225)
    evaluator = _evaluator(_dsg_with_parameters(n, [stochastic, deterministic]))

    assert [node.name for node in evaluator.inp_param_nodes] == ['rho', 'u']  # sorted by name
    assert [node.name for node in evaluator.stochastic_inp_param_nodes] == ['u']
    assert evaluator.stochastic_evaluator  # a single stochastic parameter is enough

    dsg, _, _ = evaluator.get_graph([])
    param_space = evaluator.param_space(dsg)
    assert param_space.parameter_names == ['u']
    assert param_space.n_parameters == 1
    assert param_space.joint_dist.getDimension() == 1


def test_param_space_uses_the_distributions_from_the_graph(n):
    # The distribution stored on the node is what the parameter space hands to the UQ method
    normal = InputParameterNode('u', ot.Normal(10., 2.))
    uniform = InputParameterNode('h', ot.Uniform(4., 10.))
    fixed = InputParameterNode('n_blades', 3)  # not a distribution, so it never reaches the space
    evaluator = _evaluator(_dsg_with_parameters(n, [normal, uniform, fixed]))

    dsg, _, _ = evaluator.get_graph([])
    param_space = evaluator.param_space(dsg)

    assert sorted(param_space.parameter_names) == ['h', 'u']
    distributions = {parameter.name: parameter.dist for parameter in param_space._parameters}
    assert distributions == {'u': normal.value, 'h': uniform.value}

    marginals = {name: param_space.joint_dist.getMarginal(i)
                 for i, name in enumerate(param_space.parameter_names)}

    assert marginals['u'].getMean()[0] == pytest.approx(10.)
    assert marginals['u'].getStandardDeviation()[0] == pytest.approx(2.)
    assert marginals['h'].getRange().getLowerBound()[0] == pytest.approx(4.)
    assert marginals['h'].getRange().getUpperBound()[0] == pytest.approx(10.)


def test_param_space_follows_the_branch_of_the_instance(beam):
    # The stiffness parameter is branch-local, so an instance never carries all of them
    steel, _, _ = beam.get_graph([0, 3.])
    alu, _, _ = beam.get_graph([1, 3.])

    assert [node.name for node in beam.stochastic_inp_param_nodes] == ['E_alu', 'E_steel', 'load']
    assert set(beam.param_space(steel).parameter_names) == {'E_steel', 'load'}
    assert set(beam.param_space(alu).parameter_names) == {'E_alu', 'load'}

    # Realizations reach the model as numbers, one expensive evaluation per realization of the instance's space
    beam.evaluate(steel)
    assert len(beam.seen_loads) == beam.uq_method.n_evaluations
    assert all(isinstance(load, float) for load in beam.seen_loads)


def test_evaluate_restores_parameter_values(beam):
    dsg, _, _ = beam.get_graph([0, 3.])
    beam.evaluate(dsg)

    # The loop writes realizations onto the instance; afterwards the nodes carry their own value again
    for node in dsg.inp_param_nodes:
        assert dsg.inp_param_value(node) is node.value
    assert dsg.inp_param_value(beam.par_rho) == 1.5


def test_evaluate_stores_a_stochastic_output_per_metric(beam):
    dsg, _, _ = beam.get_graph([0, 3.])
    objective_values, constraint_values = beam.evaluate(dsg)

    assert constraint_values == []
    assert len(objective_values) == 3
    # The deflection scatters with the load, so it has a fitted distribution; the mass does not depend on any
    # stochastic parameter, so it is constant over the realizations and comes back as the value itself
    deflection, mass = dsg.metric_value(beam.deflection_node), dsg.metric_value(beam.mass_node)
    assert isinstance(deflection, StochasticOutput)
    assert isinstance(mass, float)

    assert mass == pytest.approx(7.8*3.*1.5)
    assert deflection.quantile(.01) > 0.
    assert deflection.std > 0.


def test_evaluate_pairs_each_metric_with_its_own_output(constrained_beam):
    dsg, _, _ = constrained_beam.get_graph([0, 3.])
    objective_values, constraint_values = constrained_beam.evaluate(dsg)
    by_name = {objective.name: value for objective, value in zip(constrained_beam.objectives, objective_values)}

    e_steel, load, thickness = 210., 100., 3.
    assert by_name['mass'] == pytest.approx(7.8*thickness*1.5)  # deterministic: a plain value
    assert by_name['capacity'].mean == pytest.approx(e_steel*thickness**2 / load, rel=.1)
    assert by_name['deflection'].mean == pytest.approx(load / (e_steel*thickness**3), rel=.1)
    assert constraint_values[0].mean == pytest.approx(load / thickness**2, rel=.1)

    assert dsg.metric_value(constrained_beam.mass_node) == pytest.approx(by_name['mass'])
    for node, name in [(constrained_beam.capacity_node, 'capacity'), (constrained_beam.deflection_node, 'deflection')]:
        assert dsg.metric_value(node).mean == pytest.approx(by_name[name].mean)
    assert dsg.metric_value(constrained_beam.stress_node).mean == pytest.approx(constraint_values[0].mean)


def test_evaluated_instances_keep_their_own_outputs(beam):
    steel, _, _ = beam.get_graph([0, 3.])
    alu, _, _ = beam.get_graph([1, 3.])
    beam.evaluate(steel)
    beam.evaluate(alu)

    means = [dsg.metric_value(beam.deflection_node).mean for dsg in (steel, alu)]
    assert means[0] != means[1]
    assert means[0] < means[1]  # steel is stiffer, so it deflects less


def test_export_handles_stochastic_outputs(beam):
    dsg, _, _ = beam.get_graph([0, 3.])
    beam.evaluate(dsg)
    dsg._get_graph_for_export()

    title = beam.deflection_node.get_export_title()
    assert 'mean =' in title and 'sigma =' in title


def test_problem_shape_and_parameter_space(constrained_beam):
    problem = constrained_beam.get_problem()

    assert problem.n_obj == len(constrained_beam.objectives) == 3
    assert problem.n_ieq_constr == len(constrained_beam.constraints) == 1
    assert problem.n_var == len(constrained_beam.des_vars)
    # The problem knows all parameters of the template, an instance only the ones on its branch
    assert problem.param_space.parameter_names == ['E_alu', 'E_steel', 'load']  # rho_factor is deterministic
    assert [node.name for node in constrained_beam.stochastic_inp_param_nodes] == problem.param_space.parameter_names
    assert repr(problem)


def test_problem_applies_the_optimizer_conventions(constrained_beam):
    # Regression: obj_is_max and con_ref were computed but never applied, so a maximized objective was minimized
    problem = constrained_beam.get_problem()
    x = np.array([[0, 3.]])
    out = problem.evaluate(x, return_as_dictionary=True)

    i_capacity = [objective.name for objective in constrained_beam.objectives].index('capacity')
    i_mass = [objective.name for objective in constrained_beam.objectives].index('mass')
    capacity = out['f_stochastic'][0, i_capacity]

    # capacity is maximized, so it is stored negated; mass is minimized and stored as-is
    assert out['F'][0, i_capacity] < 0.
    assert capacity.mean > 0.
    assert out['F'][0, i_capacity] == pytest.approx(-Mean().scalarize(capacity))
    assert out['F'][0, i_mass] == pytest.approx(7.8*3.*1.5)

    # the constraint is 'stress <= 60', so g = stress - 60
    assert out['G'][0, 0] == pytest.approx(Mean().scalarize(out['g_stochastic'][0, 0]) - 60.)


def test_problem_evaluation_and_statistics(beam):
    problem = beam.get_problem()
    out = problem.evaluate(np.array([[0, 2.], [1, 4.]]), return_as_dictionary=True)

    assert out['F'].shape == (2, 3)
    assert np.all(np.isfinite(out['F']))

    assert out['f_stochastic'].shape == (2, 3)

    # Realizations really reach the model
    deflection = out['f_stochastic'][0, 1]
    assert isinstance(deflection, StochasticOutput)
    assert deflection.std > 0.
    assert out['F'][0, 1] == pytest.approx(Mean().scalarize(deflection))


def test_problem_scalars_take_effect():
    evaluator = BeamStochasticEvaluator(stress_ref=60.,
                                        obj_scalar=[Mean(), Margin(k=2.), Mean()],
                                        constr_scalar=[Quantile(q=.9)])
    problem = evaluator.get_problem()
    out = problem.evaluate(np.array([[0, 3.]]), return_as_dictionary=True)
    deflection, stress = out['f_stochastic'][0, 1], out['g_stochastic'][0, 0]

    # objectives are ordered by name: capacity, deflection, mass
    assert out['F'][0, 1] == pytest.approx(Margin(k=2.).scalarize(deflection))
    assert out['F'][0, 1] > deflection.mean

    # Regression: the constraint was scalarized with the objective's scalar
    assert out['G'][0, 0] == pytest.approx(Quantile(q=.9).scalarize(stress) - 60.)
    assert out['G'][0, 0] != pytest.approx(Mean().scalarize(stress) - 60.)


@pytest.mark.parametrize('scalar', [Margin(k=2.), Quantile(q=.9)])
def test_scalars_penalize_spread_of_maximized_metrics(scalar):
    given = dict(scalar.__dict__)
    evaluator = BeamStochasticEvaluator(stress_ref=60., obj_scalar=[scalar, Mean(), Mean()], constr_scalar=[scalar])
    problem = evaluator.get_problem()
    out = problem.evaluate(np.array([[0, 3.]]), return_as_dictionary=True)
    capacity = out['f_stochastic'][0, 0]

    # capacity is maximized, so its value is negated: the unfavorable side of its distribution is below the mean
    assert -out['F'][0, 0] < capacity.mean
    # stress must stay below its reference, so the unfavorable side is above the mean
    assert out['G'][0, 0] + 60. > out['g_stochastic'][0, 0].mean

    assert scalar.__dict__ == given  # the given scalar itself is not modified


@pytest.mark.parametrize('parallel_processes', [True, False])
def test_problem_evaluates_in_parallel(parallel_processes):
    x = np.array([[0, 2.], [1, 4.], [0, 3.], [1, 2.5]])
    f_serial = BeamStochasticEvaluator().get_problem().evaluate(x, return_as_dictionary=True)['F']

    problem = BeamStochasticEvaluator().get_problem(n_parallel=2, parallel_processes=parallel_processes)
    out = problem.evaluate(x, return_as_dictionary=True)

    assert problem.get_n_batch_evaluate() == 2
    assert np.all(np.isfinite(out['F']))
    assert out['F'] == pytest.approx(f_serial)  # see the same realizations as the serial loop


def test_problem_with_polynomial_chaos():
    evaluator = BeamStochasticEvaluator(uq_method=PolynomialChaos(n_evaluations=40, seed=0, degree=2))
    out = evaluator.get_problem().evaluate(np.array([[0, 2.]]), return_as_dictionary=True)

    assert np.all(np.isfinite(out['F']))
    chaos_result = out['f_stochastic'][0, 1].method_results
    assert isinstance(chaos_result, ot.FunctionalChaosResult)


def test_polynomial_chaos_sizes_the_design_with_the_parameters_of_the_instance():
    # No fixed design size: the budget follows the number of expansion terms of the instance being evaluated
    uq_method = PolynomialChaos(degree=2, samples_per_dim=2, seed=0)
    assert uq_method.n_evaluations is None

    evaluator = BeamStochasticEvaluator(uq_method=uq_method)
    steel, _, _ = evaluator.get_graph([0, 3.])
    evaluator.evaluate(steel)
    n_steel = len(evaluator.seen_loads)
    assert n_steel == uq_method.n_adaptive_samples(evaluator.param_space(steel))


def test_adaptive_pce_enriches_the_design_until_the_metamodel_is_accurate():
    uq_method = _adaptive()
    evaluator = BeamStochasticEvaluator(uq_method=uq_method)
    dsg, _, _ = evaluator.get_graph([0, 3.])
    capacity, deflection, mass = evaluator.evaluate(dsg)[0]

    # The load and the stiffness both matter, so 30 realizations do not reach the requested accuracy
    param_space = evaluator.param_space(dsg)
    n_samples = len(evaluator.seen_loads)
    assert n_samples > uq_method.n_evaluations


    i_load = param_space.parameter_names.index('load')
    assert np.allclose(evaluator.seen_loads, uq_method.get_samples(param_space, n_samples)[:, i_load])

    assert capacity.q2 >= uq_method.threshold and deflection.q2 >= uq_method.threshold
    assert capacity.r2 >= capacity.q2 and deflection.r2 >= deflection.q2

    assert isinstance(mass, float)
    assert isinstance(deflection.method_results, ot.FunctionalChaosResult)

    # The distributions of the instance are given back, whatever the size of the final design
    for node in dsg.inp_param_nodes:
        assert dsg.inp_param_value(node) is node.value


def test_adaptive_pce_keeps_to_the_sample_budget():
    # A threshold that cannot be reached, so only the maximum number of samples stops the loop
    uq_method = _adaptive(threshold=1.0, max_samples=45)
    evaluator = BeamStochasticEvaluator(uq_method=uq_method)
    dsg, _, _ = evaluator.get_graph([0, 3.])
    objective_values, _ = evaluator.evaluate(dsg)

    assert len(evaluator.seen_loads) == 45


def test_uav_example():
    from adsg_core.examples.robust_uav import RobustUAVStochasticEvaluator

    evaluator = RobustUAVStochasticEvaluator(MonteCarlo(25, seed=0), k=2.)
    assert {node.name for node in evaluator.stochastic_inp_param_nodes} == {'bsfc', 'drag_factor', 'eta_bat', 'headwind'}
    assert not evaluator.par_payload.is_stochastic

    problem = evaluator.get_problem()
    assert problem.n_obj == 2

    x = np.array([evaluator.get_random_design_vector() for _ in range(4)], dtype=float)
    out = problem.evaluate(x, return_as_dictionary=True)

    assert out['F'].shape == (4, 2)
    assert np.all(np.isfinite(out['F']))

    # endurance is maximized, so it is stored negated while the graph keeps the physical value
    assert np.all(out['F'][:, 0] < 0.)
    endurance = out['f_stochastic'][0, 0]
    assert endurance.mean > 0.
    assert endurance.std > 0.

    # The mass of the UAV does not depend on any of the uncertain parameters, so it is a plain value
    mass = out['f_stochastic'][0, 1]
    assert isinstance(mass, float)
    assert out['F'][0, 1] == pytest.approx(mass)


def test_uav_example_statistics_helper():
    from adsg_core.examples.robust_uav import RobustUAVStochasticEvaluator

    evaluator = RobustUAVStochasticEvaluator(MonteCarlo(25, seed=1), k=2.)
    dsg, _, _ = evaluator.get_graph(evaluator.get_random_design_vector())
    statistics = evaluator.evaluate_statistics(dsg)

    assert statistics['endurance_mean'] > 0.
    assert statistics['endurance_std'] > 0.
    assert statistics['endurance_robust'] < statistics['endurance_mean']
    assert statistics['mass'] > 0.

def test_in_parallel_processes():
    x = np.array([[1, 2.], [1, 2.], [0, 2.], [0, 2.]])

    problem = BeamStochasticEvaluator(uq_method=MonteCarlo(25, seed=0)) \
        .get_problem(n_parallel=3, parallel_processes=True)
    f_parallel = problem.evaluate(x, return_as_dictionary=True)['F']

    # Each worker evaluates the expansion on the same input sample, so identical design points agree
    assert f_parallel[0] == pytest.approx(f_parallel[1])
