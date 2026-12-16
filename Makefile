# Convenience targets for local verification. The canonical whole-suite
# command is `make test` (equivalent to `cargo test --workspace --all-features
# --all-targets`). See docs/testing.md for the full command matrix.

CARGO ?= cargo
PYTHON ?= python3

.PHONY: test test-default check fmt fmt-check clippy oracle bench

## Run the full Rust test suite (workspace, all features, all targets).
test:
	$(CARGO) test --workspace --all-features --all-targets

## Run the default-members (root facade + library crates) tests with default features only.
test-default:
	$(CARGO) test --all-targets

## Type-check the workspace with all features and targets.
check:
	$(CARGO) check --workspace --all-targets --all-features

## Format the workspace in place.
fmt:
	$(CARGO) fmt --all

## Verify formatting without modifying files.
fmt-check:
	$(CARGO) fmt --all --check

## Lint the workspace with all features and targets, denying warnings.
clippy:
	$(CARGO) clippy --workspace --all-targets --all-features -- -D warnings

## Verify the vector manifest checksums (stdlib-only, no NumPy needed).
oracle:
	$(PYTHON) tools/numpy_oracle/check_manifest.py

## Build and run the local NumPy-vs-Rust benchmark harness.
bench:
	$(CARGO) build --release -p numrust-bench
	./target/release/numrust-bench --json target/bench_rust.json
