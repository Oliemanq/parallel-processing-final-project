# Clustering with DBSCAN

Oliver Heisel
Clayton Mann
Trey Dunbar

## [Slides link](https://docs.google.com/presentation/d/1mdO7NlunZDF_DzulHceYN-1RrVciPCK34J90H6WGM9o/edit?usp=sharing)

## Running the programs

All executables accept the same three positional arguments:

```text
PROGRAM THREADS ELEMENTS MIN_POINTS
```

For example:

```sh
./cpuparallel 8 10000 5
./cuda1 256 10000 5
```

`THREADS` is the CPU worker count for `cpuparallel` and the CUDA threads per block for CUDA programs. The serial `cpu` program accepts the same argument for interface consistency but does not use it. Each program requires all three values to be positive integers.