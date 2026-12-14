# Base image
FROM python:3.12-slim

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (same as your original)
RUN apt-get update && apt-get install -y \
    libfontconfig1 \
    libgl1 \
    libglx0 \
    libglib2.0-0 \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Set workdir
WORKDIR /app

# Copy project files
COPY . /app

# Extras at build time (default: the core, which reads https://, s3:// and gs://; e.g. "readers")
ARG ZARRSMITH_EXTRAS=""
# Package version (set by CI for releases). Without it, setuptools-scm reads it from the .git
# folder of the build context (e.g. 0.7.2.dev10+g9d837b0 for a commit after 0.7.1).
ARG ZARRSMITH_VERSION=""

# Upgrade pip and install package
RUN pip install --upgrade pip && \
    if [ -n "$ZARRSMITH_VERSION" ]; then \
        export SETUPTOOLS_SCM_PRETEND_VERSION="$ZARRSMITH_VERSION"; \
    fi && \
    if [ -z "$ZARRSMITH_EXTRAS" ]; then \
        pip install .; \
    else \
        pip install ".[${ZARRSMITH_EXTRAS}]"; \
    fi

# Default shell
CMD ["/bin/bash"]