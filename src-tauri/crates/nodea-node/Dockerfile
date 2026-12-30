# syntax=docker/dockerfile:1
# The headless node as a container image. Build from the repository root (the
# proto build reads ../../../protos):
#
#   docker build -f src-tauri/crates/nodea-node/Dockerfile -t nodea-node .
#   docker run --rm nodea-node --backend http://host:50051 --device-id node-a \
#     --cache-dir /var/lib/nodea --token <jwt>
#
# CPU inference by default; FEATURES=vulkan builds llama.cpp's Vulkan backend
# (the runtime then also needs the host's Vulkan driver).

FROM rust:1-bookworm AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake clang libclang-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY protos protos
COPY src-tauri src-tauri
ARG FEATURES=""
# C/C++ flags for every native dependency, llama.cpp included. On x86,
# llama-cpp-sys-4 builds llama.cpp for SSE4.2 only (scalar kernels, ~2.5x
# slower); `--build-arg CFLAGS=-march=x86-64-v3 --build-arg
# CXXFLAGS=-march=x86-64-v3` targets AVX2/FMA/F16C CPUs (2013 onwards).
ARG CFLAGS=""
ARG CXXFLAGS=""
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/src/src-tauri/target \
    cd src-tauri \
    && cargo build --release --locked -p nodea-node --bin nodea-node ${FEATURES:+--features $FEATURES} \
    && cp target/release/nodea-node /usr/local/bin/nodea-node

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libssl3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --home-dir /var/lib/nodea nodea
COPY --from=build /usr/local/bin/nodea-node /usr/local/bin/nodea-node
USER nodea
VOLUME /var/lib/nodea
ENTRYPOINT ["nodea-node"]
