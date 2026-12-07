# AGENTS.md

## Repository purpose
- IPPL is a C++ Particle and fields Framework. Preserve physical correctness over stylistic cleanup.
- In this directory we model Cherenkov Diffraction Radiation. The solver extends IPPL's Standard and NonStandard FDTD potential solvers and reuses the field container of ../fel.
- Add meaningful unit tests for classes, and for functions where it is reasonable to do so. One directory under `tests/` per unit of the code (README.md maps them).
- Use Doxygen extensively, also to document the mathematics and physics: inline `\f$ ... \f$`, displayed `\f[ ... \f]`, standard LaTeX only, and cite the library key of every non-trivial equation or argument, as the headers do. Never just guess where your equation or argument might have come from or infer from second-hand notes. Instead double-check the sources latex and pdf files directly and ensure that the equations match exactly. If the match is not exact, state it clearly as a deduction and state how to deduce from the citation. If that deduction requires too many steps, check if there is a better source to cite, e.g. one that is closer to the statement you need to support.

## Build
- Configure with CMake using the project’s normal toolchain and dependency prefixes. `IPPL_ENABLE_CHDR=ON` adds this directory. The commands are in README.md.
- Build outside of source, in a directory under a canonical `build/` dir.
- Run the relevant test subset after changes (`ctest -R '^chdr\.'`, see also README.md for a list). Do not run test sets that are irrelevant to the changes you made, I mean run tests lazily - only when needed.
- External dependencies are in the _deps directory fetched with cmake (the exact setup might differ slightly in my master's projects nix environment, doesn't really matter).

## External dependencies
- heFFte and Kokkos are external dependencies.
- Prefer changing IPPL adapter/wrapper code over patching upstream dependencies.
- When a change touches parallel kernels, consider thoroughly and explain when necessary the execution space, memory space, and data movement implications.

## Physics / numerics rules
- For algorithmic changes, consider thoroughly and state expected impact on conservation, stability, and reproducibility.
- Flag any change that may alter floating-point behavior or MPI/GPU execution order.
- Add or update (usually at least one) regression/sanity test for physics-facing changes, but in a reasonable way. Do not add tests that provide no value.
- Keep an eye on parallel efficiency at least on the openmp level

## Layout and standards of this directory
- README.md maps the directory: `core/` (the code that no experiment, test or optional measurement owns), `opt-in/` (measurements and output that nothing in `core/` depends on), `apps/` (the programs), `experiments/` (one directory per group of experiments, each experiment with its specification `E<nn>.typ` and its program. `experiments/experimentDefinitions.typ` assembles the specifications as a chapter of the manual), `tests/` (one directory per unit of the code it tests), `testing/` (shared test support).
- An experiment starts as its specification `E<nn>.typ`: the question, the reference and its source, and every measurement with an identifier, its formula with explicit indices and time levels, and the name of the output that the solver writes.
- Include every header by its path from this directory, for example `#include "core/solver/ChdrSolver.h"`. Bare includes do not compile.
- No file under `core/` includes a file from `apps/`, `experiments/`, `opt-in/`, `tests/` or `testing/`.
- Name exactly what is meant: the executable, the file, the class, the quantity. Avoid general words such as "the driver", "demo" or "the shell" for a named thing.
- Internal identifiers that you are using belong to the project records, not to code, comments, CMake files, READMEs or anywhere else in ippl's source control.
- Prefer functions of 20 lines or fewer; extract coherent helpers from longer routines. Do not sacrifice good code-comments or physical correctness to achieve under 20 LOC functions. Functions that call kokkos loops/reductions should be under 20 LOC if the kokkos reduction call's lambda function's lines are not counted, and any other function must be 20 LOC or less in almost any case.
- Write READMEs and comments in precise scientific language and keep sentences well readable (in the spirit of ASD-STE100 for example).
- The pre-commit hook runs clang-format and cmake-format; keep every file clean under both.
- Always respect the solver's LevelContract. Never create hardcoded redundant spatial or time offset implementations that assume a certain contract. Use the information of the constructed levelContract.
- If a struct or class is used somewhere as passed to a template argument that expects a certain concept, static_assert(Concept<MyStruct>) after the struct or class definition.
  If such a concept only implicitly exists but the code does not enforce it, think about whether it might be worthwhile naming / defining that explicitly.

## Typst manual authorship

- The user authors the Typst manual. Treat `manual.typ`, its module-local chapter
  files, and the authored files under `docs/manual/` (including the preamble and
  bibliography) as user-owned. Do not create, rewrite, reformat or otherwise edit
  them unless the user explicitly requests the particular manual or template edit.
  A general research, implementation or documentation-upkeep request does not grant
  permission to edit the manual. Reading, compiling and reviewing it are allowed.
- When work adds or changes a derivation, formulation, implementation contract,
  validation result or known limitation relevant to the manual, notify the user
  and suggest the content to add or revise. Name the chapter or topic, explain the
  proposed change and its assumptions, and link the scientific sources, code
  symbols and supporting evidence. Distinguish proposals from implemented behavior
  and measured results. Suggest corrections to the user's text rather than applying them.
- Keep these suggestions in the conversation and the existing task notes when
  available, not in the manual itself. Summarize outstanding suggestions alongside
  final validation results. The handoff is the agent's responsibility; the user's
  writing does not block implementation completion. Do not claim a suggestion was
  incorporated unless the user confirms it or the corresponding text exists.
- Continue to maintain code comments, Doxygen and operational READMEs as the task
  requires; they have a separate role from the user-authored manual.

# Naming Conventions
- Variables should use camel casing
- Compile time constants should use capital casing
- Member variables must be suffixed with `_m`

# Math

Mathematical constants should be obtained from `Kokkos::numbers` (moved out of `experimental` in Kokkos 4). Any instance of a mathematical function in host-only code should use symbols from the standard library, e.g. `std::sqrt`. Any instances occurring in device-code or code that might be run on a device (such as those marked with `KOKKOS_INLINE_FUNCTION`) should use the symbols from Kokkos, e.g. `Kokkos::sqrt`, to ensure performance and portability on GPUs.

# Template parameters
Yes, you can use template parameters when they provide a benefit. However try to constrain the types as much as possible.
General template type parameters can be confusing as a user of the function/class has to figure out what its purpose is.
Try to mitigate this with good naming, c++ concepts and other such strategies. Most of the template params refer to
the same concepts and appear in various places, so such concepts must be explicitly named.
