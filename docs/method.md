# Method

## Dictionary matching

In each voxel, the MRF signal is $s = \rho d(T_1, T_2, B_1) + n$, where $d$ is the simulated signal evolution over the 500 TRs and the complex factor $\rho$ contains PD, receive sensitivity and phase. The reconstruction provides the subspace coefficients $c=\Phi^H s$ with the temporal basis $\Phi$ (500 × 5). The dictionary contains the projected signals $a=\Phi^H d$ on a grid of T1, T2 and B1.

At the grid point nearest the measured B1, dictionary matching selects the atom with the highest normalized correlation,

$$
\hat a = \arg\max_a \frac{|a^H c|}{\lVert a\rVert},\qquad
\mathrm{PD} = \frac{|\hat a^H c|}{\lVert \hat a\rVert^2}.
$$

For white complex Gaussian noise in the coefficients this is the maximum-likelihood estimate. Its precision is limited by the grid, and a finer grid makes the search slower.

## Network

The network is a multilayer perceptron with residual blocks that works on one voxel at a time. We rotate $c$ so that its first coefficient is real and positive, then divide by its norm. If the first coefficient vanishes, the largest coefficient sets the phase. Zero signals return zero maps. The real and imaginary parts of the five coefficients and B1 form the 11 inputs. The outputs are T1, T2 and the ratio $\mathrm{PD}/\lVert c\rVert$, each on a logarithmic scale. This ratio does not depend on the signal amplitude. Multiplying it by $\lVert c\rVert$ gives PD. Finally, we scale PD so that its 99.9th percentile over positive fitted values is 1. We use the nearest rank and keep values above 1.

The small network has three residual blocks of width 256, the large one four of width 512.

## Training

We draw random atoms and B1 values from the training dictionary, add complex Gaussian noise, and match the noisy signals to the dictionary. The network learns to return the matched values, so it reproduces the estimate of dictionary matching but interpolates between grid points. If we trained on the simulated T1 and T2 instead, the network would estimate a central value among tissues that could explain a noisy signal. This estimate would depend on the training distribution.

The norm of the noise is 0–30% of the signal norm for three quarters of the training signals and 30–150% for the rest. The loss is the Huber loss with a threshold of 0.005 on the normalized logarithmic scale, with weight 0.5 each for T1 and T2 and 0.1 for the PD ratio.

## Signal simulation

The dictionary is computed with extended phase graphs (EPG). The sequence consists of an inversion, an inversion time of 15 ms, 500 excitations with varying flip angle (TR 12.5 ms, TE 1.75 ms, gradient spoiling after each echo) and a recovery time of 1.2 s included in the last TR. We simulate two consecutive acquisitions and use the second, because each acquisition of a scan starts from the magnetization left by the previous one.

We make two assumptions in the simulation.

- The inversion is complete and independent of B1. All other flip angles scale with B1.
- RF pulses are instantaneous. Slice profile, magnetization transfer and diffusion are not modeled.

## PD correction

PD contains the receive sensitivity. The optional correction estimates it as a smooth field with N4 (ANTsTorch), on a grid reduced by a factor of 3. The correction uses all voxels with PD above 0.08, a spline mesh of 2, 4 and 8 elements per axis, and at most 100, 70 and 40 iterations. The correction is scaled to a median factor of 1 within the foreground, and T1 and T2 do not change.
