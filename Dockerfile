FROM nvidia/cuda:11.1.1-runtime-ubuntu18.04

# Base utilities
RUN apt-get update && \
	apt-get install -y wget curl git python3 m4 && \
	apt-get clean && \
	rm -rf /var/lib/apt/lists/*
    

# Miniconda
ENV CONDA_DIR /opt/conda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
	/bin/bash ~/miniconda.sh -b -p /opt/conda

# Conda in path
ENV PATH=$CONDA_DIR/bin:$PATH


# Conda install packages
RUN conda install -y numpy scipy pandas pip matplotlib
RUN conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia

RUN pip install attrdict==2.0.1
RUN pip install cupy==12.0.0
RUN pip install Gymnasium==0.26.3
RUN pip install networkx==3.1
RUN pip install pretty_errors==1.2.25

