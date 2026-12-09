FROM dolfinx/dolfinx:v0.9.0@sha256:628f40dd62c7f37962ccadc5a745f23d52c56b2ac3ad9b9b6a86c567c07aa27b

COPY --from=astral/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /usr/local/bin/

ENV PKG_CONFIG_PATH=/usr/local/dolfinx-complex/lib/pkgconfig:$PKG_CONFIG_PATH \
    CMAKE_PREFIX_PATH=/usr/local/dolfinx-complex/lib/cmake:$CMAKE_PREFIX_PATH \
    PETSC_ARCH=linux-gnu-complex128-32 \
    PYTHONPATH=/usr/local/dolfinx-complex/lib/python3.12/dist-packages:$PYTHONPATH \
    LD_LIBRARY_PATH=/usr/local/dolfinx-complex/lib:$LD_LIBRARY_PATH

ENV LIBGL_ALWAYS_SOFTWARE=true \
    LIBGL_KOPPER_DISABLE=true \
    MESA_DEBUG=silent \
    MESA_ERROR_BACKTRACE_DISABLE=1 \
    MESA_LOADER_DRIVER_OVERRIDE=llvmpipe

RUN apt-get update && apt-get install -y --no-install-recommends \
    texlive-latex-base \
    texlive-latex-recommended \
    texlive-latex-extra \
    texlive-fonts-recommended \
    texlive-fonts-extra \
    dvipng \
    cm-super \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/lsa-fw-env \
    UV_PROJECT_ENVIRONMENT=/opt/lsa-fw-env \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
ENV PATH=/opt/lsa-fw-env/bin:$PATH

COPY pyproject.toml uv.lock /tmp/lsa-fw/
RUN uv venv --python /usr/bin/python3.12 "$VIRTUAL_ENV" \
 && echo /dolfinx-env/lib/python3.12/site-packages > "$VIRTUAL_ENV/lib/python3.12/site-packages/dolfinx-env.pth" \
 && uv sync --project /tmp/lsa-fw --locked --no-cache --compile-bytecode \
 && rm -rf /tmp/lsa-fw
