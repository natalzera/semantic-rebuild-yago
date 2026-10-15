# Pick a tag that matches the CUDA driver of the arandu nodes
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /workspace

# Add here anything imported by preprocess/tools, method/tools and metrics/tools
# (for example rdflib or requests, if you use them).
RUN pip install --no-cache-dir \
    "sentence-transformers>=5.0" \
    networkx \
    numpy \
    matplotlib \
    python-slugify \
    rdflib \
    requests

# The project itself is mounted at /workspace by docker run, not copied here.