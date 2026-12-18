# Docker image for the NeuroX Hugging Face Space.
# It downloads the project code from GitHub and adds the two weight files
# that you upload to the Space (weights/densenet.pt, weights/autoencoder.pt).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs the app as a normal user with id 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    MPLCONFIGDIR=/tmp/mpl
WORKDIR /home/user

# Project code (rebuild the Space to pick up new GitHub commits)
RUN git clone --depth 1 https://github.com/Ankush-S803/NeuroX.git app
WORKDIR /home/user/app

# CPU-only PyTorch is much smaller than the default GPU build
RUN pip install --no-cache-dir --user \
        --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir --user -r deploy/huggingface/requirements-deploy.txt

# Trained weights, uploaded to the Space next to this Dockerfile
COPY --chown=user weights/ weights/

EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
