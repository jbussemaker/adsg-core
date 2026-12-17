"""
MIT License

Copyright: (c) 2024, Deutsches Zentrum fuer Luft- und Raumfahrt e.V.
Contact: jasper.bussemaker@dlr.de

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import math
import numpy as np
from typing import *
from adsg_core.graph.adsg import DSGType
from adsg_core.graph.adsg_nodes import MetricNode
from adsg_core.optimization.dv_output_defs import *
from adsg_core.optimization.graph_processor import *

if TYPE_CHECKING:
    from sb_arch_opt.uncertainty import *

__all__ = ['DSGEvaluator', 'ADSGEvaluator']


class DSGEvaluator(GraphProcessor):
    """
    Base class for implementing an evaluator that directly evaluates DSG instances.
    Override _evaluate to implement the evaluation.

    Extends `GraphProcessor`, so all its functions are also available.
    """

    def __init__(self, graph: DSGType, encoding_timeout: float = None, encoder_type: SelChoiceEncoderType = None, uq_method: Optional[UQMethod] = None,
                 obj_scalar: Optional[List[Scalarization]] = None, constr_scalar: Optional[List[Scalarization]] = None,):
        self.uq_method = uq_method
        self.obj_scalar = obj_scalar
        self.constr_scalar = constr_scalar
        super().__init__(graph, encoding_timeout, encoder_type)

    def get_problem(self, n_parallel=None, parallel_processes=True):
        """Get an SBArchOpt problem instance."""
        if not self.stochastic_evaluator:
            from adsg_core.optimization.problem import DSGArchOptProblem
            return DSGArchOptProblem(self, n_parallel=n_parallel, parallel_processes=parallel_processes)
        else:
            from adsg_core.optimization.stochastic.stochastic_problem import DSGStochasticArchOptProblem
            if self.uq_method is None:
                raise RuntimeError(f'No uq method specified for {self.__class__.__name__}')
            return DSGStochasticArchOptProblem(self,
                                               self.uq_method,
                                               self.obj_scalar,
                                               self.constr_scalar,
                                               n_parallel=n_parallel, parallel_processes=parallel_processes)

    def _choose_metric_type(self, objective: Objective, constraint: Constraint) -> Union[Objective, Constraint]:
        raise RuntimeError(f'Metric {objective.name} can either be an objective or a constraint! '
                           f'Specify the metric type using node.type = MetricType.x')

    @property
    def stochastic_evaluator(self) -> bool:
        return len(self.stochastic_param_nodes) > 0

    def evaluate(self, dsg: DSGType) -> Tuple[List[EvaluationOutput], List[EvaluationOutput]]:
        """
        Evaluate a DSG instance. Returns a list of objective values and a list of constraint values.
        """

        # Evaluate the DSG instance
        metric_nodes = dsg.metric_nodes

        if self.stochastic_evaluator:
            value_map = self._evaluate_stochastic(dsg, metric_nodes)
        else:
            value_map = self._evaluate(dsg, metric_nodes)

        # Set metric values
        for metric_node in metric_nodes:
            dsg.set_metric_value(metric_node, value_map.get(metric_node, math.nan))

        # Associate values to objectives
        objective_values = [value_map.get(objective.node, math.nan) for objective in self.objectives]

        # Associate values to constraints: if the constraint does not exist in this DSG instance, set value to ref
        constraint_values = [value_map.get(constraint.node, math.nan)
                             if constraint.node in metric_nodes else constraint.ref
                             for constraint in self.constraints]

        return objective_values, constraint_values

    def param_space(self, dsg: DSGType) -> StochasticParameterSpace:
        """
        Return a stochastic parameter space corresponding to all stochastic parameters present on DSG instance.
        Only stochastic parameters are used to build a StochasticParameterSpace.
        """
        from sb_arch_opt.uncertainty import StochasticParameterSpace, StochasticParameter
        parameters = []
        parameters_nodes = dsg.inp_param_nodes
        for parameter_node in parameters_nodes:
            if parameter_node.is_stochastic:
                dist = parameter_node.value
                parameters.append(StochasticParameter(parameter_node.name, dist, ref=parameter_node))

        return StochasticParameterSpace(parameters)

    @staticmethod
    def _set_param_realizations(dsg: DSGType, param_space: StochasticParameterSpace, samples: np.ndarray, i_realization: int):
        realized = {param.ref: param.sample for param in param_space.param_realization(samples, i_realization)}
        parameters = dsg.inp_param_nodes
        for parameter_node in parameters:
            # Stochastic parameters get their realization, deterministic ones keep their fixed value
            dsg.set_inp_param_value(parameter_node, realized.get(parameter_node, parameter_node.value))

    def _evaluate_stochastic(self, dsg: DSGType, metric_nodes: List[MetricNode]) -> Dict[MetricNode, EvaluationOutput]:
        """
        Implement _evaluate() with evaluation code for each realized sample stored on DSG.
        """
        if self.uq_method is None:
            raise RuntimeError('SBArchOpt UQ method is missing')

        # Sample the stochastic parameters
        param_space = self.param_space(dsg)
        n_evaluations = self.uq_method.n_adaptive_samples(param_space) if self.uq_method.n_evaluations is None else None
        stochastic_samples = self.uq_method.get_samples(param_space, n_evaluations=n_evaluations)
        param_nodes = dsg.inp_param_nodes

        eval_list = []
        iteration = 0
        is_completed = False
        eval_kwargs = None

        while not is_completed:
            # Set parameter realizations on the graph
            self._set_param_realizations(dsg, param_space, stochastic_samples, iteration)

            # Evaluate architecture for a realized sample
            value_map = self._evaluate(dsg, metric_nodes)
            row = np.zeros(len(metric_nodes)) * np.nan
            for j, objective in enumerate(self.objectives):
                row[j] = value_map.get(objective.node, math.nan)
            for j, constraint in enumerate(self.constraints):
                n_obj = len(self.objectives)
                row[j+n_obj] = value_map.get(constraint.node, math.nan)
            eval_list.append(row)

            iteration += 1

            is_completed = iteration == stochastic_samples.shape[0]
            if is_completed:
                if self.uq_method.adaptive_uq_method:
                    is_completed, stochastic_samples, eval_kwargs = self.uq_method.train_and_validate(stochastic_samples,
                                                                                                      np.asarray(eval_list), param_space,
                                                                                                      **(eval_kwargs or {}))

        # Apply UQ method to process the results and return StochasticResult for this DSG instance
        outputs = self.uq_method.process_results(eval_list, input_samples=stochastic_samples, param_space=param_space, **(eval_kwargs or {}))

        # After UQ reset the parameter node to store its distribution
        for parameter_node in param_nodes:
            dsg.set_inp_param_value(parameter_node, parameter_node.value)

        # Return metric map
        metric_map = {}
        for i, objective in enumerate(self.objectives):
            if objective.node in metric_nodes:
                metric_map[objective.node] = outputs[i]
        for i, constraint in enumerate(self.constraints):
            if constraint.node in metric_nodes and outputs[n_obj+i] is not None:
                metric_map[constraint.node] = outputs[n_obj+i]

        return metric_map

    def _evaluate(self, dsg: DSGType, metric_nodes: List[MetricNode]) -> Dict[MetricNode, float]:
        """
        Implement this function to provide DSG evaluation.
        Should return a mapping from metric node to float (NaN is allowed).
        """
        raise NotImplementedError


ADSGEvaluator = DSGEvaluator  # Backward compatibility