FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libglew-dev \
    xorg-dev \
    libgl1-mesa-dev \
    libgl1-mesa-glx \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . /app

RUN mkdir -p build && cd build && \
    cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo .. && \
    make -j$(nproc)

RUN python3 -m pip install --upgrade pip

ARG BENCHMARK=false

RUN if [ "$BENCHMARK" = "true" ]; then \
        echo "=== Installing Benchmark Dependencies ===" && \
        pip3 install -r requirements.benchmark.txt; \
    else \
        echo "=== Installing Default Dependencies ===" && \
        pip3 install torch==1.12.0+cpu -f https://download.pytorch.org/whl/torch_stable.html && \
        pip3 install -r requirements.txt; \
    fi

ENV ROBOT_DESIGN_DATA_DIR=/app/data/
ENV PYTHONPATH=/app

CMD ["/bin/bash"]