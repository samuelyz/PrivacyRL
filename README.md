## Docker Instructions

### Build Command
`docker build --rm -t dprl:v1 -f Dockerfile .`

### Run interactively
After building the docker image the easiest way is to run the code interactively.
An interactive docker container should be spun up using the following:

`docker run -it --ipc=host --gpus all -v /path/to/data/storage:/mnt/ -v /path/to/repo:/home dprl:v1`

This will initialise the docker container and runs of the experiment will save the run data to your desired data storage folder.

The experiments can be run in the docker container by running the bash script:

`bash ./home/run.sh`

