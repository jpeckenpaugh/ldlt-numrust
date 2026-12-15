# Reproducible build/test environment for the numrust workspace.
#
# Python 3.12 is provided for the optional NumPy oracle tooling under
# tools/numpy_oracle. The Rust stable toolchain (with rustfmt/clippy and the
# cross-compilation targets used by CI) is installed via rustup.

FROM python:3.12-slim-bookworm

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    CARGO_TERM_COLOR=always

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable \
        --component rustfmt --component clippy \
        --target wasm32-unknown-unknown --target thumbv7em-none-eabi

WORKDIR /app

# Install the pinned NumPy oracle environment in its own layer.
COPY tools/numpy_oracle/requirements.txt tools/numpy_oracle/requirements.txt
RUN pip install --no-cache-dir -r tools/numpy_oracle/requirements.txt

# Build and test the full workspace.
COPY . .
RUN cargo test --workspace --all-features --all-targets

CMD ["cargo", "test", "--workspace", "--all-features", "--all-targets"]
