# RegimeSynth scenario service — one command from nothing to a working endpoint.
#
#   docker build -t regimesynth .
#   docker run --rm -p 8800:8800 regimesynth
#   open http://127.0.0.1:8800/
#
# The image carries the generator checkpoints, so it serves without any market
# data: inference needs weights, not the option cache. Training does need the
# cache and is therefore not possible inside this image — that is the honest
# boundary, documented in DEPLOY.md.
#
# `/stress` additionally runs a QuantLab strategy spec. QuantLab is not public,
# so the image ships without it and that one endpoint returns an error until a
# checkout is mounted:
#   docker run --rm -p 8800:8800 -v "$HOME/quantlab:/opt/quantlab:ro" \
#     -e RS_QUANTLAB_DIR=/opt/quantlab regimesynth

FROM python:3.11-slim

# git is needed at build time only, to fetch the engine the package imports.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt

# CPU-only torch: the generator is ~1.6 MB and runs on a laptop. Pulling the
# CUDA build would add gigabytes to the image for nothing.
COPY requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.8.0 \
 && pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1

# The backtest engine supplies the market-snapshot, pricing and calendar code
# that rs/ imports.
#
# While banknifty-backtest is private, an anonymous clone fails. Two ways round
# it, in order of preference:
#
#   1. Have a checkout beside this one and build with it in context:
#        docker build -t regimesynth --build-arg ENGINE_SRC=local \
#          -f regimesynth/Dockerfile .
#      (run from the PARENT directory holding both checkouts)
#   2. Make the repo public, or pass a token:
#        docker build -t regimesynth --build-arg GH_TOKEN=ghp_xxx .
ARG ENGINE_SRC=clone
ARG ENGINE_REPO=github.com/KTapas27/banknifty-backtest.git
ARG ENGINE_REF=main
ARG GH_TOKEN=
RUN if [ "$ENGINE_SRC" = "clone" ]; then \
      if [ -n "$GH_TOKEN" ]; then AUTH="$GH_TOKEN@"; else AUTH=""; fi; \
      git clone --depth 1 --branch "$ENGINE_REF" \
        "https://$AUTH$ENGINE_REPO" /opt/banknifty-backtest; \
    fi

# With ENGINE_SRC=local the build context is the parent of both checkouts.
COPY . /opt/ctx
RUN if [ -d /opt/ctx/regimesynth ]; then \
      mv /opt/ctx/regimesynth /opt/regimesynth; \
      [ -d /opt/ctx/banknifty-backtest ] \
        && mv /opt/ctx/banknifty-backtest /opt/banknifty-backtest || true; \
    else mv /opt/ctx /opt/regimesynth; fi
WORKDIR /opt/regimesynth

ENV RS_ENGINE_DIR=/opt/banknifty-backtest \
    RS_QUANTLAB_DIR=/opt/quantlab \
    PYTHONUNBUFFERED=1

# Fail the build rather than ship an image whose results do not reproduce.
RUN python3 verify.py

EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python3 -c "import urllib.request,sys; \
      sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8800/health',timeout=4).status==200 else 1)"

# 0.0.0.0 so the port mapping reaches it. The service has no authentication:
# publish it only behind one.
CMD ["python3", "scenario_api.py", "--port", "8800", "--host", "0.0.0.0"]
