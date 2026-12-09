# syntax=docker/dockerfile:1

ARG RUST_IMAGE=rust:1.100-slim-trixie

FROM ${RUST_IMAGE} AS builder
WORKDIR /src

COPY Cargo.toml Cargo.lock rustfmt.toml README.md LICENSE ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=rmatch-target,target=/src/target,sharing=locked \
    cargo build --locked --release -p rmatch-cli -p rmatch-service \
    && install -D target/release/rmatch /out/rmatch \
    && install -D target/release/rmatchd /out/rmatchd \
    && install -D target/release/rmatch-mcp /out/rmatch-mcp

FROM debian:trixie-slim AS runtime

ARG RMATCH_GIT_SHA=unknown
LABEL org.opencontainers.image.title="rmatch" \
      org.opencontainers.image.description="Probabilistic Rust Entity Resolution engine, read-only real-time matching daemon (rmatchd), Waterfall Explorer UI, and MCP server" \
      org.opencontainers.image.source="https://github.com/unbatch/rmatch" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.revision="${RMATCH_GIT_SHA}"

# System root CAs and jemalloc (returns dirty pages to the OS without glibc arena
# fragmentation under frequent snapshot hot-reloads).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libjemalloc2 \
    && ln -s /usr/lib/*/libjemalloc.so.2 /usr/local/lib/libjemalloc.so \
    && test -f /usr/local/lib/libjemalloc.so \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /var/lib/rmatch rmatch

WORKDIR /var/lib/rmatch
COPY --from=builder /out/rmatch /usr/local/bin/rmatch
COPY --from=builder /out/rmatchd /usr/local/bin/rmatchd
COPY --from=builder /out/rmatch-mcp /usr/local/bin/rmatch-mcp
COPY LICENSE /usr/share/doc/rmatch/LICENSE
COPY examples/model_kz_entities.toml /etc/rmatch/model.toml

RUN mkdir -p /var/lib/rmatch/data \
    && chown -R rmatch:rmatch /var/lib/rmatch

USER rmatch
ENV LD_PRELOAD=/usr/local/lib/libjemalloc.so \
    MALLOC_CONF=dirty_decay_ms:5000,muzzy_decay_ms:10000 \
    RMATCH_BIND=0.0.0.0:8090 \
    RMATCH_SNAPSHOT_DIR=/var/lib/rmatch/data
EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8090/healthz || exit 1

ENTRYPOINT ["/usr/local/bin/rmatchd"]
CMD ["--help"]
