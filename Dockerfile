FROM nvidia/cuda:11.1.1-runtime-ubuntu18.04

# Base utilities
RUN apt-get update && \
	apt-get install -y wget curl git python3 m4 && \
#	pip install git+https://github.com/MaxHalford/vose && \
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

RUN pip install gymnasium

# RUN conda install -y pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch




# If old cuda image, may need to rotate keys. Doesn't really work so better off just downloading new cuda img.
#RUN apt-key del 7fa2af80 && apt-get install wget
#RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb && dpkg -i cuda-keyring_1.0-1_all.deb

# Pip install version
#RUN apt-get update && apt-get install -y python3.8 && apt-get install -y python3-pip && apt-get install -y libjpeg-dev zlib1g-dev
#RUN pip3 install -U setuptools && \
#pip3 install Pillow && \
#pip3 install numpy pandas torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113

