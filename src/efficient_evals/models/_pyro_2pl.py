"""The multidimensional 2PL model of tinyBenchmarks, as a py-irt model.

This module needs the `irt` extra (py-irt, PyTorch, Pyro) and is only imported when a model is
fitted.

py-irt 0.8 ships a `multidim_2pl` model, but it is not the one tinyBenchmarks used: the stock
model gives each item one difficulty per dimension and forces discriminations to be positive.
tinyBenchmarks was run on the authors' fork of py-irt (github.com/felipemaiapolo/py-irt), whose
model is

    P(system l answers item i correctly) = sigmoid( sum_d ( a_id * theta_ld  -  b_i ) )

with one difficulty b_i per item, discriminations a_i that may take either sign, and
hierarchical normal priors. The model and guide below reproduce that fork's `multidim_2pl`
(MIT licence, copyright 2019 John Lalor and Pedro Rodriguez, with the tinyBenchmarks authors'
changes). py-irt's trainer, optimiser and configuration are used unchanged.
"""

from __future__ import annotations

from typing import Any

import pyro
import pyro.distributions as dist
import torch
import torch.distributions.constraints as constraints
from py_irt.models.abstract_model import IrtModel


class TinyBenchmarks2PL(IrtModel):  # type: ignore[misc]
    """Multidimensional 2PL with one difficulty per item (see the module docstring).

    The logits are computed in one of two ways, chosen from the data at hand (see `logits`):
    one matrix product when every system has a response on every item, and a lookup per
    observation otherwise. `fast_path = False` forces the second; tests use it to compare them.
    """

    fast_path: bool = True

    def __init__(
        self,
        *,
        num_items: int,
        num_subjects: int,
        dims: int = 2,
        verbose: bool = False,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            device=device, num_items=num_items, num_subjects=num_subjects, verbose=verbose
        )
        self.dims = dims
        self._grid: tuple[torch.Tensor, torch.Tensor, bool] | None = None

    def _is_full_grid(self, subjects: torch.Tensor, items: torch.Tensor) -> bool:
        """Whether the observations are every (system, item) pair, systems outermost, in order.

        Checked once per pair of index tensors (the trainer passes the same ones at every step).
        """
        if self._grid is None or self._grid[0] is not subjects or self._grid[1] is not items:
            n = self.num_subjects * self.num_items
            full = (
                subjects.numel() == n
                and items.numel() == n
                and bool(
                    torch.equal(
                        subjects,
                        torch.arange(self.num_subjects, device=subjects.device).repeat_interleave(
                            self.num_items
                        ),
                    )
                )
                and bool(
                    torch.equal(
                        items,
                        torch.arange(self.num_items, device=items.device).repeat(self.num_subjects),
                    )
                )
            )
            self._grid = (subjects, items, full)
        return self._grid[2]

    def logits(
        self,
        ability: torch.Tensor,
        disc: torch.Tensor,
        diff: torch.Tensor,
        subjects: torch.Tensor,
        items: torch.Tensor,
    ) -> torch.Tensor:
        """Logit of a right answer for each observation: sum_d ( a_id * theta_ld - b_i ).

        ability [system, dims], disc [item, dims], diff [item, 1]; `subjects` and `items` give
        the system and the item of each observation.

        Complete data (every system on every item, in order): the logits of all pairs are the
        matrix  ability @ disc.T - dims * diff.T,  read row by row. Anything else, such as data
        with missing responses: the parameters are looked up for each observation, as in the
        authors' code. Both evaluate the same formula; only the order of the additions differs.
        """
        if self.fast_path and self._is_full_grid(subjects, items):
            return (ability @ disc.T - self.dims * diff.T).reshape(-1)
        return (disc[items] * ability[subjects] - diff[items]).sum(dim=-1)

    def export(self) -> dict[str, Any]:
        return {
            "ability": pyro.param("loc_ability").data.tolist(),
            "diff": pyro.param("loc_diff").data.tolist(),
            "disc": pyro.param("loc_disc").data.tolist(),
        }

    def predict(self, subjects: Any, items: Any, params_from_file: Any = None) -> Any:
        params = params_from_file if params_from_file is not None else self.export()
        ability = torch.tensor([params["ability"][i] for i in subjects])
        diff = torch.tensor([params["diff"][i] for i in items])
        disc = torch.tensor([params["disc"][i] for i in items])
        return torch.sigmoid((disc * ability - diff).sum(dim=-1)).numpy()

    def get_model(self) -> Any:
        return self.model_hierarchical

    def get_guide(self) -> Any:
        return self.guide_hierarchical

    def _scalar(self, value: float) -> torch.Tensor:
        return torch.tensor(value, device=self.device)

    def model_hierarchical(
        self, subjects: torch.Tensor, items: torch.Tensor, obs: torch.Tensor
    ) -> None:
        with pyro.plate("mu_b_plate", 1):
            mu_b = pyro.sample("mu_b", dist.Normal(self._scalar(0.0), self._scalar(10.0)))
        with pyro.plate("u_b_plate", 1):
            u_b = pyro.sample("u_b", dist.Gamma(self._scalar(1.0), self._scalar(1.0)))
        with pyro.plate("mu_theta_plate", self.dims):
            mu_theta = pyro.sample("mu_theta", dist.Normal(self._scalar(0.0), self._scalar(10.0)))
        with pyro.plate("u_theta_plate", self.dims):
            u_theta = pyro.sample("u_theta", dist.Gamma(self._scalar(1.0), self._scalar(1.0)))
        with pyro.plate("mu_gamma_plate", self.dims):
            mu_gamma = pyro.sample("mu_gamma", dist.Normal(self._scalar(0.0), self._scalar(10.0)))
        with pyro.plate("u_gamma_plate", self.dims):
            u_gamma = pyro.sample("u_gamma", dist.Gamma(self._scalar(1.0), self._scalar(1.0)))

        with pyro.plate("thetas", self.num_subjects, dim=-2, device=self.device):
            with pyro.plate("theta_dims", self.dims, dim=-1):
                ability = pyro.sample("theta", dist.Normal(mu_theta, 1.0 / u_theta))
        with pyro.plate("bs", self.num_items, dim=-2, device=self.device):
            with pyro.plate("bs_dims", 1, dim=-1):
                diff = pyro.sample("b", dist.Normal(mu_b, 1.0 / u_b))
        with pyro.plate("gammas", self.num_items, dim=-2, device=self.device):
            with pyro.plate("gamma_dims", self.dims, dim=-1):
                disc = pyro.sample("gamma", dist.Normal(mu_gamma, 1.0 / u_gamma))

        with pyro.plate("observe_data", obs.size(0)):
            logits = self.logits(ability, disc, diff, subjects, items)
            pyro.sample("obs", dist.Bernoulli(logits=logits), obs=obs)

    def guide_hierarchical(
        self, subjects: torch.Tensor, items: torch.Tensor, obs: torch.Tensor
    ) -> None:
        def positive(name: str, shape: Any) -> torch.Tensor:
            return pyro.param(
                name, torch.ones(shape, device=self.device), constraint=constraints.positive
            )

        def free(name: str, shape: Any) -> torch.Tensor:
            return pyro.param(name, torch.zeros(shape, device=self.device))

        with pyro.plate("mu_b_plate", 1):
            pyro.sample("mu_b", dist.Normal(free("loc_mu_b", 1), positive("scale_mu_b", 1)))
        with pyro.plate("u_b_plate", 1):
            pyro.sample("u_b", dist.Gamma(positive("alpha_b", 1), positive("beta_b", 1)))
        with pyro.plate("mu_theta_plate", self.dims):
            pyro.sample(
                "mu_theta",
                dist.Normal(free("loc_mu_theta", self.dims), positive("scale_mu_theta", self.dims)),
            )
        with pyro.plate("u_theta_plate", self.dims):
            pyro.sample(
                "u_theta",
                dist.Gamma(positive("alpha_theta", self.dims), positive("beta_theta", self.dims)),
            )
        with pyro.plate("mu_gamma_plate", self.dims):
            pyro.sample(
                "mu_gamma",
                dist.Normal(free("loc_mu_gamma", self.dims), positive("scale_mu_gamma", self.dims)),
            )
        with pyro.plate("u_gamma_plate", self.dims):
            pyro.sample(
                "u_gamma",
                dist.Gamma(positive("alpha_gamma", self.dims), positive("beta_gamma", self.dims)),
            )

        with pyro.plate("thetas", self.num_subjects, dim=-2, device=self.device):
            with pyro.plate("theta_dims", self.dims, dim=-1):
                pyro.sample(
                    "theta",
                    dist.Normal(
                        free("loc_ability", [self.num_subjects, self.dims]),
                        positive("scale_ability", [self.num_subjects, self.dims]),
                    ),
                )
        with pyro.plate("bs", self.num_items, dim=-2, device=self.device):
            with pyro.plate("bs_dims", 1, dim=-1):
                pyro.sample(
                    "b",
                    dist.Normal(
                        free("loc_diff", [self.num_items, 1]),
                        positive("scale_diff", [self.num_items, 1]),
                    ),
                )
        with pyro.plate("gammas", self.num_items, dim=-2, device=self.device):
            with pyro.plate("gamma_dims", self.dims, dim=-1):
                pyro.sample(
                    "gamma",
                    dist.Normal(
                        free("loc_disc", [self.num_items, self.dims]),
                        positive("scale_disc", [self.num_items, self.dims]),
                    ),
                )
