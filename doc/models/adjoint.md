# LSA-FW Adjoint-Based Sensitivity

## Notation and scope

We study the generalized eigenvalue problem (EVP)

$$
\mathbf{A}(\mu)\,\mathbf{v}=\sigma\,\mathbf{B}\,\mathbf{v}, \tag{1}
$$

with parameter vector $\mu\in\mathbb{R}^p$.
Throughout, $\mathbf{v}$ denotes a **direct (right) eigenvector**, $\mathbf{a}$ the **adjoint (left) eigenvector**, $\sigma\in\mathbb{C}$ the eigenvalue, $\mathbf{A}$ the linearized stability operator (non-Hermitian in general; it is the right-hand side of $\mathbf{B}\,\dot{\mathbf{q}} = \mathbf{A}\mathbf{q}$, as assembled by `LinearizedNavierStokesAssembler`), and $\mathbf{B}$ the mass matrix (possibly singular for incompressible formulations).
Conjugate transpose is $(\cdot)^H$.


## Motivation

Adjoint modes reduce eigenvalue sensitivity to just one direct solve, one adjoint solve, and cheap projections.
After computing a direct eigenpair $(\sigma,\mathbf{v})$ of $(1)$, one can obtain the adjoint mode $\mathbf{a}$ from the (discrete) adjoint problem

$$
\mathbf{A}(\mu)^H\,\mathbf{a}=\sigma^*\,\mathbf{B}^H\,\mathbf{a}.
$$

Then, for each parameter component $\mu_i$,

$$
\boxed{\displaystyle
\frac{\partial \sigma}{\partial \mu_i}
= \frac{\mathbf{a}^{H}\,(\partial_{\mu_i}\mathbf{A})\,\mathbf{v}}
       {\mathbf{a}^{H}\mathbf{B}\,\mathbf{v}} }.
$$

This is a key result that will be derived later in this document.

Once $(\mathbf{v},\mathbf{a})$ is known, each sensitivity component can be obtained from a single single inner product; no additional eigen-solves are required.

### Cost model and scaling

#### Finite-difference baseline (no adjoint)

To obtain $\partial \sigma/\partial \mu_i$ by finite differences one must

1. reassemble $\mathbf{A}(\mu\pm \delta \mathbf{e}_i)$ (full FE integration + BC application),
2. re-solve the eigenproblem (often with shift–invert; typically the dominant cost), and
3. repeat for $i=1,\dots,p$.

Consequently, cost scales like

$$
\underbrace{(2p)}_{\text{central differences}}
\times \big(\underbrace{C_{\mathrm{asm}}}_{\text{full assembly}}
+\underbrace{C_{\mathrm{eig}}}_{\text{eigen-solve}}\big),
$$

which is prohibitive for moderate/large $p$ or large 3D problems where $C_{\mathrm{eig}}$ (factorizations) dominates.

#### Adjoint route

By using the adjoint theory, once can instead compute:

1. One direct eigenpair $(\sigma,\mathbf{v})$: cost $\approx C_{\mathrm{eig}}$.
2. One adjoint eigenvector $\mathbf{a}$ by solving the transposed EVP (or by requesting left eigenvectors in the same SLEPc run) - cost $\approx C_{\mathrm{eig}}$.
    * No FE reassembly; at most a sparse transpose $\mathbf{A}\mapsto \mathbf{A}^{H}$.

3. For each $\mu_i$, evaluate the numerator $\mathbf{a}^{H}(\partial_{\mu_i}\mathbf{A})\mathbf{v}$:
   * If $\partial_{\mu_i}\mathbf{A}$ has an **explicit** term (e.g. $-\tfrac{1}{\mathrm{Re}^{2}}\Delta$), apply the preassembled operator (or a single FE form) to $\mathbf{v}$ and dot with $\mathbf{a}$.
   * If it has an **implicit** baseflow term, compute the baseflow sensitivity once via a *linear* steady-Jacobian solve (reuse Newton Jacobian/factorization), then evaluate the corresponding convection/shear forms on $\mathbf{v}$ and $\mathbf{a}$.

Thus, the total cost in this case is

$$
2\,C_{\mathrm{eig}}
\;+\;\underbrace{C_{\mathrm{bf\text{-}sens}}}_{\text{optional, once per physical parameter}}
\;+\;\underbrace{p\,C_{\mathrm{ip}}}_{\text{$p$ inner products / form applications}},
$$

with $C_{\mathrm{ip}}\ll C_{\mathrm{eig}}$ and $C_{\mathrm{bf\text{-}sens}}\ll C_{\mathrm{eig}}$ (one linear solve on the steady Jacobian, typically reusable).

### Practical consequences

* **One adjoint gives all sensitivities.** After computing $\mathbf{a}$ once, $\partial \sigma/\partial \mu_i$ for any number of parameters reduces to $\mathbf{a}^{H}(\partial_{\mu_i}\mathbf{A})\mathbf{v}$.
* **Matrix transposes, not reassembly.** The adjoint EVP uses $\mathbf{A}^{H}$; PETSc/SLEPc avoid FE re-integration and preserve sparsity/partitioning.
* **Reuse heavy factorizations.** With shift–invert, the expensive factorization for the direct problem has an adjoint analogue performed once.
Finite differences would repeat factorizations per parameter perturbation.
* **Favorable parallel behavior.** No parameter-dependent reassembly implies less communication, and better cache locality.
Operator applications and inner products are bandwidth-bound and scale well.


## Theoretical Background

### Generalized Eigenproblem in Global Stability Theory

We consider a steady incompressible flow $\mathbf{u}(\mathbf{x}, \mu)$ (with pressure $p(\mathbf{x}, \mu)$) that depends on a parameter $\mu$ (e.g., the Reynolds number).
Small perturbations $\mathbf{u}'(\mathbf{x}, t)$ about this base state evolve according to the linearized Navier-Stokes operator, as described in [LSA-FW FEM operators](./fem-operators.md).

Seeking normal-mode solutions $\mathbf{u}'(\mathbf{x}, t) = \mathbf{v}(\mathbf{x}) e^{\sigma t}$ leads to a generalized eigenvalue problem for the perturbation fields.
In discretized form (e.g., after FEM discretization), this can be written as $(1)$, where $\mathbf{A}$ is the system matrix (in our case, the linear stability operator) depending on the baseflow and parameters, $\mathbf{B}$ is the mass matrix, $\sigma$ is the complex eigenvalue ($\sigma = \alpha + \mathrm{i}\omega$, for growth rate $\alpha$ and frequency $\omega$), and $\mathbf{v}$ is the direct eigenvector.

For the incompressible Navier–Stokes equations, $\mathbf{A}$ is generally non-Hermitian and $\mathbf{B}$ is singular (containing zero rows/columns associated with pressure degrees of freedom).

The **adjoint** eigenproblem is defined by the bi-orthogonal eigenvectors $\mathbf{a}$ satisfying

$$
\mathbf{a}^H \mathbf{A}(\mu) = \sigma^* \mathbf{a}^H \mathbf{B} \tag{2},
$$

where $\mathbf{a}$ is the adjoint eigenvector associated with $\sigma^*$ (the complex conjugate of $\sigma$).

### Total Derivative of an Eigenvalue via Adjoint Theory

The main goal of this study is to analyze the sensitivity of the eigenvalue $\sigma$ to a small change in the parameter $\mu$.
Note that $\mu$ can affect the eigenvalue both explicitly, through the coefficients in $\mathbf{A}$ that depend on $\mu$, and implicitly, via the baseflow.

The total derivative $d\sigma/d\mu$ can be obtained using an adjoint-based approach.

Differentiating (1) with respect to $\mu$, noting that $\sigma = \sigma(\mu)$ and $\mathbf{v} = \mathbf{v}(\mu)$, we obtain

$$
(\partial_\mu \mathbf{A})\mathbf{v} + \mathbf{A}(\partial_\mu \mathbf{v}) - (\partial_\mu \sigma)\mathbf{B}\mathbf{v} - \sigma \mathbf{B} (\partial_\mu \mathbf{v}) = 0, \tag{3}
$$

where $\partial_\mu \equiv \frac{\partial}{\partial \mu}$.
Using (1), equation (3) simplifies to

$$
(\partial_\mu \mathbf{A})\mathbf{v} - (\partial_\mu \sigma) \mathbf{B} \mathbf{v} + (\mathbf{A} - \sigma \mathbf{B})(\partial_\mu \mathbf{v})=0.
$$

The term $(\mathbf{A}-\sigma \mathbf{B})(\partial_\mu \mathbf{v})$ vanishes when projected onto the adjoint mode $\mathbf{a}$, since $\mathbf{a}^H(\mathbf{A}-\sigma \mathbf{B})=0$ by (2).
Taking the inner product with $\mathbf{a}^H$ and using this adjoint orthogonality, we isolate the eigenvalue derivative

$$
\frac{d\sigma}{d\mu} = \frac{\mathbf{a}^H(\partial_\mu \mathbf{A})\mathbf{v}}{\mathbf{a}^H\mathbf{B}\mathbf{v}}, \tag{4}
$$

which is the *total* derivative of the eigenvalue with respect to the parameter.

Equation (4) is the fundamental sensitivity result: it shows that the eigenvalue drift $d\sigma$ is proportional to the structural perturbation $d\mathbf{A}$ applied to the system, weighted by the direct and adjoint mode shapes.

This equation is the basis for eigenvalue sensitivity analysis in global stability as reviewed by Luchini and Bottaro [[1]](#references).
In particular, (4) reproduces the expression used to define baseflow sensitivity and optional perturbations, and it underlies the 'wavemaker' analysis of Giannetti and Luchini [[2]](#references) for global modes.

> Remark: In practice, one often scales $\mathbf{a}$ and $\mathbf{v}$ such that $\mathbf{a}^H \mathbf{B} \mathbf{v} = 1$, in which case $d\sigma/d\mu = \mathbf{a}^H (\partial_\mu \mathbf{A})\mathbf{v}$.

### Structural sensitivity (wavemaker)

Giannetti and Luchini [[2]](#references) perturb the operator by a localized feedback, $\delta\mathbf{A} = \delta(\mathbf{x}-\mathbf{x}_0)\,\mathbf{C}_0$, acting on the velocity.
By $(4)$, with $\langle\mathbf{a},\mathbf{v}\rangle = \int_\Omega \mathbf{a}^{*}\cdot\mathbf{v}\, d\Omega = \mathbf{a}^H\mathbf{B}\mathbf{v}$,

$$
\delta\sigma = \frac{\mathbf{a}^{*}(\mathbf{x}_0)\cdot\mathbf{C}_0\,\mathbf{v}(\mathbf{x}_0)}{\langle\mathbf{a},\mathbf{v}\rangle},
\qquad
|\delta\sigma| \le \lVert\mathbf{C}_0\rVert\, S_w(\mathbf{x}_0),
\qquad
S_w(\mathbf{x}) = \frac{\lVert\mathbf{a}(\mathbf{x})\rVert\,\lVert\mathbf{v}(\mathbf{x})\rVert}{\lvert\langle\mathbf{a},\mathbf{v}\rangle\rvert}.
$$

`sensitivity.compute_receptivity_from_modes` evaluates $S_w$ from the velocity parts of both modes, projects it onto the pressure space and scales it to unit maximum, so the denominator only sets the scale.

### Baseflow Sensitivity Equations

The parametric derivative $\partial_\mu \mathbf{A}$ in $(4)$ generally consists of two parts,

* an explicit $\mu$-dependence (e.g., coefficients like $1/\text{Re}$ in the operator), and
* an implicit dependence through the baseflow $\mathbf{\overline{u}}(\mu)$.

The latter arises because the baseflow itself changes with $\mu$, altering the linearized operator.

To compute this *implicit* component, one must obtain the sensitivity of the baseflow to the parameter, $\mathbf{\overline{u}}_\mu(x) \equiv \partial \mathbf{\overline{u}}/\partial \mu$ (and similarly $\overline{p}_\mu$ for pressure).
This is accomplished by differentiating the steady-state governing equations with respect to $\mu$.

As detailed in the [LSA-FW baseflow solver](solver-baseflow.md) documentation, the baseflow $(\overline{\mathbf{u}}, \overline{p})$ satisfies the incompressible Navier-Stokes equations, 

$$
\left\lbrace
\begin{align*}
(\mathbf{\overline{u}} \cdot \nabla ) \mathbf{\overline{u}} + \nabla \overline{p} - \frac{1}{\text{Re}} \Delta\mathbf{\overline{u}} = \mathbf{f} \\
\nabla \cdot \mathbf{\overline{u}} = 0
\end{align*}\right., \tag{5}
$$

where the parameter $\mu$ can, for example, be $\mu = \text{Re}$, or enter the equations via fluid properties, boundary conditions or forcing.

Differentiating $(5)$ with respect to $\mu$ yields a linear system for the baseflow sensitivity.
For the case of $\mu = \text{Re}$ with no forcing, this differentiation gives 

$$
\left\lbrace
\begin{align*}
(\mathbf{\overline{u}} \cdot \nabla )\partial_\text{Re} \mathbf{\overline{u}} + (\mathbf{\partial_\text{Re} \overline{u}} \cdot \nabla )\mathbf{\overline{u}} + \nabla \partial_\text{Re} \overline{p} - \frac{1}{\text{Re}} \Delta\partial_\text{Re} \mathbf{\overline{u}} =-\frac{1}{\text{Re}^2} \Delta \mathbf{\overline{u}} \\
\nabla \cdot \partial_\text{Re} \mathbf{\overline{u}} = 0
\end{align*}\right.. \tag{6}
$$

Here the right-hand side comes from the explicit $\text{Re}$-dependence of the diffusion term.

Equation $(6)$ is a linear inhomogeneous Navier–Stokes system. Its boundary conditions are the derivatives of the baseflow ones: where the baseflow Dirichlet data do not depend on $\text{Re}$ (inlet, walls), $\partial_\text{Re}\overline{\mathbf{u}} = 0$.

In more general terms, for an arbitrary parameter $\mu$, we would write the steady-state equations as $F(\mathbf{\overline{u}},\mu)=0$ and obtain the linearized system

$$
\mathcal{L}_B(\mathbf{\overline{u}}) = -F_\mu(\mathbf{\overline{u}},\mu) \tag{7}
$$

where $\mathcal{L}_B(\mathbf{\overline{u}})$ is the Jacobian of the steady Navier–Stokes operator with respect to the state, and $-F_\mu$ is the partial derivative of the steady equations with respect to the parameter (the source term).
Equation $(6)$ is a specific instance of $(7)$. 

Solving this linear system yields $\mathbf{\overline{u}}_\mu(\mathbf{\overline{x}})$, the rate of change of the baseflow with the parameter. 

In summary, $\mathbf{\overline{u}}_\mu$ quantifies the indirect effect of the parameter on the flow (through altering the base state).


## Perturbation Operator Variation due to Baseflow Change

The baseflow enters the linearized operator only through the convection and shear terms.
With $\mathbf{A}$ the right-hand side of the linearized equations, its Fréchet derivative with respect to $\overline{\mathbf{u}}$ in the direction $\mathbf{w}$, acting on a perturbation $q = (\mathbf{u}', p')$, is

$$
(\partial_{\overline{\mathbf{u}}}\mathbf{A})[\mathbf{w}]\,q = -(\mathbf{w}\cdot\nabla)\mathbf{u}' - (\mathbf{u}'\cdot\nabla)\mathbf{w}. \tag{8}
$$

The parameter dependence of $\mathbf{A}$ therefore splits into

$$
\partial_\mu \mathbf{A} = \underbrace{(\partial_\mu \mathbf{A})_\text{explicit}}_{\text{coeff. change}} + \underbrace{(\partial_{\overline{\mathbf{u}}}\mathbf{A})[\overline{\mathbf{u}}_\mu]}_{\text{baseflow change}}. \tag{9}
$$

Inserted into $(4)$, with $\mathbf{a}^H\mathbf{B}\mathbf{v} = 1$, the baseflow contribution is

$$
\mathbf{a}^{H}\left[(\partial_{\overline{\mathbf{u}}}\mathbf{A})[\overline{\mathbf{u}}_{\mu}]\right]\mathbf{v}
= -\int_{\Omega} \mathbf{a}^{*}\cdot\Big[(\overline{\mathbf{u}}_{\mu}\cdot\nabla)\mathbf{v}+(\mathbf{v}\cdot\nabla)\overline{\mathbf{u}}_{\mu}\Big]\, d\Omega. \tag{10}
$$

The two terms of $(10)$ do not coincide after integration by parts: moving the derivative onto $\mathbf{a}^*$ in the second term produces the transposed adjoint gradient (Marquet, Sipp and Jacquin [[4]](#references)).
LSA-FW evaluates $(10)$ as written, which is exact.

## Case: Eigenvalue Sensitivity to Reynolds

Only the viscous term depends explicitly on $\text{Re}$.
In weak form it reads $-\text{Re}^{-1}\int_\Omega \nabla\mathbf{u}':\nabla\mathbf{v}^{*}\, d\Omega$, so

$$
\mathbf{a}^{H}\big(\partial_{\text{Re}}\mathbf{A}\big)_{\text{explicit}}\mathbf{v}
= +\frac{1}{\text{Re}^{2}}\int_{\Omega} \nabla \mathbf{v} : \nabla \mathbf{a}^{*}\, d\Omega. \tag{11}
$$

The sign is positive because increasing $\text{Re}$ weakens viscous damping: for $\mathbf{a} = \mathbf{v}$ the integral is positive.
If pressure Dirichlet conditions are imposed on outlets, the operator also contains the boundary term $\text{Re}^{-1}\int_{\Gamma_\text{out}} (\nabla\mathbf{u}'\,\mathbf{n})\cdot\mathbf{v}^{*}\, ds$, whose $\text{Re}$-derivative adds $-\text{Re}^{-2}\int_{\Gamma_\text{out}} (\nabla\mathbf{v}\,\mathbf{n})\cdot\mathbf{a}^{*}\, ds$ to $(11)$, and the analogous term to the right-hand side of $(6)$.

Adding $(10)$ with $\mu = \text{Re}$,

$$
\frac{d\sigma}{d\text{Re}}
= \frac{1}{\text{Re}^{2}}\int_{\Omega} \nabla \mathbf{v} : \nabla \mathbf{a}^{*}\, d\Omega
- \int_{\Omega} \mathbf{a}^{*}\cdot\Big[(\overline{\mathbf{u}}_{\text{Re}}\cdot\nabla)\mathbf{v}+(\mathbf{v}\cdot\nabla)\overline{\mathbf{u}}_{\text{Re}}\Big]\, d\Omega. \tag{12}
$$

Both integrals are evaluated at the baseflow of the nominal $\text{Re}$, and $\overline{\mathbf{u}}_{\text{Re}}$ solves $(6)$ at that baseflow.
Pressure does not appear, because $\mathbf{B}$ weights only the velocity components.
The real part of $(12)$ is the growth-rate sensitivity and the imaginary part the frequency sensitivity.

## Assumptions

* The analysis is first order in $d\mu$. Larger parameter changes need higher-order derivatives (Müller et al. [[3]](#references)) or a new linearization.
* At the discrete level no integration by parts is needed: $(11)$ and $(10)$ are the weak forms of the assembled operator, evaluated with the discrete modes. Dirichlet rows of the assembled matrices are identity rows, and both modes vanish on them for any eigenvalue $\sigma \neq 1$.

## Implementation in LSA-FW

`sensitivity.EigenSensitivitySolver` takes the baseflow, the baseflow boundary conditions and the assembled pair $(\mathbf{A}, \mathbf{B})$ (complex PETSc build):

```python
solver = EigenSensitivitySolver(spaces, bcs, baseflow, re, A=A, M=M, tags=facet_tags, target=target)
d_sigma = solver.evaluate()
```

`evaluate` runs four steps, which can also be called one by one:

1. `solve_direct_mode` computes $(\sigma, \mathbf{v})$ by shift-invert around the target.
2. `solve_adjoint_mode` solves $\mathbf{A}^{H}\mathbf{a} = \sigma^{*}\mathbf{B}^{H}\mathbf{a}$ by shift-invert around $\sigma^*$ and scales $\mathbf{a}$ so that $\mathbf{a}^{H}\mathbf{B}\mathbf{v} = 1$.
3. `compute_baseflow_sensitivity` assembles the steady Jacobian at the baseflow and solves $(6)$ with homogeneous Dirichlet data.
4. `evaluate_sensitivity` assembles $(11)$ plus $(10)$ as one UFL form, reusing `VariationalForms.viscous`, `viscous_outlet` and `convection_shear`.

All factorizations use LU with MUMPS (or SuperLU_dist) when PETSc provides it.

The unit test `tests/unit/sensitivity/test_eigen_sensitivity.py` compares $(12)$ with a central finite difference of the eigenvalue, $(\sigma(\text{Re}+\delta) - \sigma(\text{Re}-\delta))/2\delta$, on a developing channel flow, with and without pressure outlet conditions.

## References

[1] Luchini, P., Bottaro, A. (2014). Adjoint Equations in Stability Analysis. *Annual Review of Fluid Mechanics*, 46, 493–517. (Supplemental Appendix cited in this repo)

[2] Giannetti, F., Luchini, P. (2007). Structural sensitivity of the first instability of the cylinder wake. *J. Fluid Mech.*, 581, 167–197.

[3] Müller, J. S., Knechtel, S. J., et al. (2024). Combining Bayesian optimization with adjoint-based gradients for efficient control of flow instabilities.

[4] Marquet, O., Sipp, D., Jacquin, L. (2008). Sensitivity analysis and passive control of cylinder flow. *J. Fluid Mech.*, 615, 221–252.