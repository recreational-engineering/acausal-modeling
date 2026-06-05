#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sympy as sp

class AcausalEquation:
    def __init__(self, **kwargs):
        self._symbols = None
        self._unknowns_old = None
        self._knowns_old = None
        self._result_symbolical = None
        self._result = None

        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def inputs(self):
        return {key: value for key, value in self.__dict__.items() if not key.startswith('_') and key not in ['equation']}

    @property
    def symbols(self):
        if self._symbols is None:
            self._symbols = {}
            for id, key in enumerate(self.inputs):
                self._symbols[key] = sp.Symbol(key)
        return self._symbols

    @property
    def unknowns(self):
        return {key: value for key, value in self.inputs.items() if not key.startswith('_') and value is None}

    @property
    def knowns(self):
        return {key: value for key, value in self.inputs.items() if not key.startswith('_') and value is not None}

    @property
    def flag_unknowns_change(self):
        return self.unknowns != self._unknowns_old

    @property
    def flag_knowns_change(self):
        return self.knowns != self._knowns_old

    @property
    def result_symbolical(self):
        if self._result_symbolical is None or self.flag_unknowns_change:
            self._result_symbolical = self.solve_symbolical()
            self._unknowns_old = self.unknowns
        return self._result_symbolical

    @property
    def result(self):
        if self._result is None or self.flag_knowns_change:
            self._result = self.solve_substituted()
            self._knowns_old = self.knowns
        return self._result

    def solve_symbolical(self):
        if len(self.unknowns) != 1:
            raise ValueError("Equation must have exactly one unknown to solve symbolically.")
        result_symbolical = sp.solve(self.equation, self.symbols[list(self.unknowns.keys())[0]])
        if not result_symbolical:
            raise ValueError(f"Could not solve for {self.unknowns}")
        return result_symbolical

    def solve_substituted(self):
        subs = {self.symbols[key]: value for key, value in self.inputs.items() if value is not None}
        evaluated = [sol.evalf(subs=subs) for sol in self.result_symbolical]
        result = evaluated[0] if len(evaluated) == 1 else evaluated
        return result

    def print_symbolical(self):
        print(str(list(self.unknowns.keys())[0]) + " = " + str(self.result_symbolical[0]))

class AcausalUncertainty(AcausalEquation):
    def __init__(self, mean: object, **kwargs):
        super().__init__(**kwargs)
        self._mean = mean
        self._partial_derivatives = None
        self._equation = None

        for key, value in kwargs.items():
            setattr(self, key, value)
        self._sigma_symbols = {}
        for key, value in self._mean.inputs.items():
            self._sigma_symbols[key] = sp.Symbol(f'sigma_{key}')
        for key, value in self._mean.knowns.items():
            setattr(self, key, value)
            if not hasattr(self, f'sigma_{key}'):
                setattr(self, f'sigma_{key}', 0)
        for key, value in self._mean.unknowns.items():
            setattr(self, f'sigma_{key}', None)

    @property
    def partial_derivatives(self):
        if self._partial_derivatives is None:
            self._partial_derivatives = {}
            for key in self._mean.symbols:
                self._partial_derivatives[key] = sp.diff(self._mean.result_symbolical[0], self._mean.symbols[key])
        return self._partial_derivatives

    @property
    def equation(self):
        if self._equation is None:
            terms = []
            for key in self._mean.knowns:
                term = (self.partial_derivatives[key] * self._sigma_symbols[key])**2
                terms.append(term)
            self._equation = sp.Eq(self._sigma_symbols[list(self._mean.unknowns.keys())[0]], sp.sqrt(sum(terms)))
        return self._equation

if __name__ == "__main__":
    class EqMassVolumeDensity(AcausalEquation):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.equation = sp.Eq(self.symbols['mass'], self.symbols['density'] * self.symbols['volume'])

    eq_mass_volume_density = EqMassVolumeDensity(mass=10, density=None, volume=50)
    print('---')
    eq_mass_volume_density.print_symbolical()
    print('knowns = ' + str(eq_mass_volume_density.knowns))
    print('unknowns = ' + str(eq_mass_volume_density.unknowns))
    print(eq_mass_volume_density.result)

    eq_mass_volume_density.density = 1000
    eq_mass_volume_density.mass = None
    print('---')
    eq_mass_volume_density.print_symbolical()
    print('knowns = ' + str(eq_mass_volume_density.knowns))
    print('unknowns = ' + str(eq_mass_volume_density.unknowns))
    print(eq_mass_volume_density.result)

    sigma_mass_volume_density = AcausalUncertainty(mean = eq_mass_volume_density, sigma_density=10, sigma_volume=0.1, sigma_mass=None)
    print('---')
    sigma_mass_volume_density.print_symbolical()
    print('knwons = ' + str(sigma_mass_volume_density.knowns))
    print('unknowns = ' + str(sigma_mass_volume_density.unknowns))
    print(sigma_mass_volume_density.result)
