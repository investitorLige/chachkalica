# ds-eval: video evals run through DeepStream 9.1 — the same decoder, Triton
# (nvinferserver) and NvSORT tracker production uses — plus the TensorRT 10.16
# builder that compiles the engines it serves. See deepstream/dsrunner/.
#
# Code is mounted, not copied (docker-compose.yml): deepstream/dsrunner and the
# trainer's ml/trt_export builder, so a runner change needs no image rebuild.
FROM nvcr.io/nvidia/deepstream:9.1-triton-multiarch

COPY deepstream/requirements.txt /opt/ds-eval/requirements.txt
# --break-system-packages: the image's python is the system one (no venv), and
# pyservicemaker lives in its dist-packages. The import check makes a broken
# resolve fail the build rather than the first eval.
RUN pip install --no-cache-dir --break-system-packages -r /opt/ds-eval/requirements.txt \
    && python3 -c "import numpy, tensorrt, onnx, modelopt.onnx.autocast, yaml; \
assert numpy.__version__.startswith('1.'), numpy.__version__; \
assert tensorrt.__version__ == '10.16.0.72', tensorrt.__version__; \
print('ds-eval deps ok', numpy.__version__, tensorrt.__version__, onnx.__version__)"

WORKDIR /app
ENV PYTHONPATH=/app/deepstream:/app/friendy_chachkalica \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1
CMD ["python3", "-m", "dsrunner.server"]
