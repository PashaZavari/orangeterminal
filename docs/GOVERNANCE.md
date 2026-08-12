# Standard Governance

Orange Score separates **software versioning** from **score-specification versioning**.

## Patch implementation change

A numerical optimization, refactor, parallelization change, or data-adapter fix that preserves the standardized score mapping may increment the software version without changing the score specification.

## Specification change

Any change to component formulas, weights, constants, horizons, confidence shrinkage, manifold penalty, or classification cutoffs requires a new Orange Score specification version.

## Proposed process

1. Open a methodology issue.
2. Supply equations and rationale.
3. Add walk-forward evidence against the frozen prior specification.
4. Add unit and regression tests.
5. Publish a changelog entry and new specification document.
6. Preserve code capable of reproducing prior major specifications when practical.
