Understanding the mathematical underpinnings of digital signal processing algorithms like wavelet transforms can be significantly aided by seeing the explicit mathematical formulations. Below, I will provide a detailed explanation of the provided Python code for the forward and inverse wavelet transforms, focusing heavily on the raw LaTeX mathematical expressions implemented in each section.

For clarity, we denote:
* $N_f$: Number of frequency bins (`Nf`)
* $N_t$: Number of time bins (`Nt`)
* $X_{in}$: Input frequency-domain data (`data` or `freq_strain`)
* $\Phi$: Fourier-domain phase factors (`phif`)
* $D$: Temporary array for IFFT input (`DX`)
* $D_{trans}$: Output of IFFT (`DX_trans`)
* $W$: Wavelet transform output (`wave`)
* $W_{in}$: Input wavelet coefficients for inverse transform (`wave_in`)
* $P$: Temporary array for FFT input (`prefactor2s`)
* $F_{trans}$: Output of FFT (`fft_prefactor2s`)
* $R$: Reconstructed frequency-domain output (`res`)

---

## Forward Wavelet Transform

The forward transform takes frequency-domain input data and converts it into time-frequency wavelet coefficients.

### 1. Overall Structure: `transform_wavelet_freq_helper` and `__core`

The `transform_wavelet_freq_helper` function initializes the output `wave` array and a temporary array `DX`, then calls the JIT-compiled `__core` function.

The `__core` function iterates through each "frequency bin" $f_{bin}$ from $0$ to $N_f$. For each $f_{bin}$, it performs the following steps:
1.  **Prepare for IFFT**: Calls `__fill_wave_1` to populate the temporary array $D$.
2.  **Inverse Fast Fourier Transform (IFFT)**: Applies the IFFT to $D$.
3.  **Unpack Results**: Calls `__fill_wave_2` to store the IFFT output $D_{trans}$ into the final output $W$.

The IFFT operation can be mathematically represented as:
$$D_{trans}[n] = \frac{1}{N_t} \sum_{k=0}^{N_t-1} D[k] e^{j 2\pi k n / N_t} \quad \text{for } n = 0, 1, \dots, N_t-1$$
In the code, this is `np.fft.ifft(DX, Nt)`.

### 2. Preparing for IFFT: `__fill_wave_1`

This function constructs the frequency-domain array $D$ for the current $f_{bin}$ using segments of the input data $X_{in}$ and the phase factors $\Phi$. This process can be interpreted as applying a frequency-domain filter and re-arranging coefficients.

The central index for $D$ (where DC or base frequency components are placed) is $i_{base} = \lfloor N_t/2 \rfloor$.
The base index for accessing $X_{in}$ related to the current $f_{bin}$ is $jj_{base} = f_{bin} \cdot \lfloor N_t/2 \rfloor$.

**Special handling for the center component:**

If $f_{bin} = 0$ or $f_{bin} = N_f$:

$$D[i_{base}] = \frac{1}{2} \Phi[0] \cdot X_{in}[jj_{base}]$$

Else ($0 < f_{bin} < N_f$):

$$D[i_{base}] = \Phi[0] \cdot X_{in}[jj_{base}]$$

**Loop for other components:**


A loop iterates for $jj$ from $start = jj_{base} + 1 - \lfloor N_t/2 \rfloor$ to $end = jj_{base} + \lfloor N_t/2 \rfloor - 1$.


Within this loop, two critical indices are calculated:

* $j = |jj - jj_{base}|$ (This indexes into the $\Phi$ array, representing a frequency offset from the center of the current window).
* $i = i_{base} - jj_{base} + jj$ (This maps the original global index $jj$ to a new local index $i$ within the $D$ array, effectively shifting the data).

**Conditional assignments within the loop:**

If $(f_{bin} = N_f \text{ and } jj > jj_{base})$ or $(f_{bin} = 0 \text{ and } jj < jj_{base})$:

$$D[i] = 0$$

Else if $j \neq 0$ (i.e., not the center component already handled above):

$$D[i] = \Phi[j] \cdot X_{in}[jj]$$

This process effectively creates a windowed and shifted version of the input frequency data, multiplied by the phase factors $\Phi$, preparing it for the IFFT to yield time-domain wavelet coefficients for a specific $f_{bin}$. 

The array $\Phi$ thus acts as the frequency response of an analysis filter.

### 3. Unpacking IFFT Results: `__fill_wave_2`

This function takes the time-domain IFFT output $D_{trans}$ and unpacks its real and imaginary components into the appropriate locations in the final real-valued wavelet coefficient matrix $W$.

Let $\sqrt{2}$ be denoted by $\sqrt{2}$.

If $f_{bin} = 0$: (Low-frequency component, stored in even rows of the first column)

For $n = 0, 2, \dots, N_t-2$:

$$W[n, 0] = \text{Re}(D_{trans}[n]) \cdot \sqrt{2}$$

If $f_{bin} = N_f$: (High-frequency component, stored in odd rows of the first column)

For $n = 0, 2, \dots, N_t-2$:

$$W[n+1, 0] = \text{Re}(D_{trans}[n]) \cdot \sqrt{2}$$

Note the use of `n+1` for the row index, interleaving with the $f_{bin}=0$ components in the first column.

Else ($0 < f_{bin} < N_f$): (Intermediate frequency components)

For $n = 0, 1, \dots, N_t-1$:

If $(n + f_{bin}) \pmod 2 \neq 0$ (i.e., $n+f_{bin}$ is odd):

$$W[n, f_{bin}] = -\text{Im}(D_{trans}[n])$$

Else ($n+f_{bin}$ is even):

$$W[n, f_{bin}] = \text{Re}(D_{trans}[n])$$

This unpacking scheme stores the real part or the negative imaginary part of the complex time-domain coefficients, depending on the parity (even/odd) of $n+f_{bin}$, into the real-valued wavelet output matrix $W$. 

I think Matt+Cornish did this for efficient storage of real-valued coefficients.

---

## Inverse Wavelet Transform

The inverse transform reconstructs the original frequency-domain data from the wavelet coefficients.

### 1. Overall Structure: `inverse_wavelet_freq_helper_fast` and `__core`


The `inverse_wavelet_freq_helper_fast` function prepares the input wavelet coefficients $W_{in}$ (by transposing) and initializes temporary arrays $P$ and $R$. It then calls the JIT-compiled `__core` function.

The `__core` function iterates through each "frequency bin" $m$ from $0$ to $N_f$. For each $m$, it performs the following steps:

1.  **Prepare for FFT**: Calls `__pack_wave_inverse` to populate the temporary array $P$.
2.  **Fast Fourier Transform (FFT)**: Applies the FFT to $P$.
3.  **Unpack Results**: Calls `__unpack_wave_inverse` to accumulate the FFT output $F_{trans}$ into the final reconstructed frequency-domain array $R$.

The FFT operation can be mathematically represented as:

$$F_{trans}[k] = \sum_{n=0}^{N_t-1} P[n] e^{-j 2\pi k n / N_t} \quad \text{for } k = 0, 1, \dots, N_t-1$$

In the code, this is `np.fft.fft(prefactor2s)`.

### 2. Packing Wavelet Coefficients: `__pack_wave_inverse`

This function takes the real-valued wavelet coefficients from $W_{in}$ and reconstructs the complex time-domain array $P$ for the current $m$ (corresponding to $f_{bin}$). This is the inverse of the `__fill_wave_2` operation.

If $m = 0$:

For $n = 0, 1, \dots, N_t-1$:

$$P[n] = \frac{1}{\sqrt{2}} W_{in}[(2n) \pmod{N_t}, 0]$$

This retrieves the even-indexed rows from the first column of $W_{in}$ and scales them.

If $m = N_f$:

For $n = 0, 1, \dots, N_t-1$:

$$P[n] = \frac{1}{\sqrt{2}} W_{in}[(2n) \pmod{N_t} + 1, 0]$$

This retrieves the odd-indexed rows from the first column of $W_{in}$ and scales them.

Else ($0 < m < N_f$):

For $n = 0, 1, \dots, N_t-1$:

Let $val = W_{in}[n, m]$

If $(n + m) \pmod 2 \neq 0$ (i.e., $n+m$ is odd):

$$P[n] = -j \cdot val$$

Else ($n+m$ is even):

$$P[n] = val$$

This reconstructs the complex time-domain signal $P[n]$. 

If $W_{in}[n, m]$ was the real part of $D_{trans}[n]$, $P[n]$ becomes the real part. 

If $W_{in}[n,m]$ was the negative imaginary part of $D_{trans}[n]$, then $P[n]$ becomes $j$ times the imaginary part (since $val = -\text{Im}(D_{trans}[n]) \implies P[n] = -j(-\text{Im}(D_{trans}[n])) = j \text{Im}(D_{trans}[n])$).

This is precisely how the complex time-domain $D_{trans}$ was originally stored.



### 3. Unpacking FFT Results: `__unpack_wave_inverse`


This function takes the frequency-domain FFT output $F_{trans}$ and accumulates its components into the final reconstructed frequency-domain array $R$. This is the inverse of the `__fill_wave_1` operation.

The array $R$ is initialized to zeros and values are added to it, signifying an accumulation or summation process over the different $m$ (or $f_{bin}$) contributions.

If $m = 0$ or $m = N_f$:

For $i_{ind} = 0, 1, \dots, \lfloor N_t/2 \rfloor - 1$:

Let $i = |m \cdot \lfloor N_t/2 \rfloor - i_{ind}|$

Let $ind3 = (2i) \pmod{N_t}$

$$R[i] = R[i] + F_{trans}[ind3] \cdot \Phi[i_{ind}]$$

If $m = N_f$, an additional component is handled for $i_{ind} = \lfloor N_t/2 \rfloor$:

Let $i = |m \cdot \lfloor N_t/2 \rfloor - \lfloor N_t/2 \rfloor|$


Let $ind3 = 0$

$$R[i] = R[i] + F_{trans}[ind3] \cdot \Phi[\lfloor N_t/2 \rfloor]$$


Else ($0 < m < N_f$):

Let $ind31_{curr} = (N_t/2 \cdot m) \pmod{N_t}$

Let $ind32_{curr} = (N_t/2 \cdot m) \pmod{N_t}$

For $i_{ind} = 0, 1, \dots, \lfloor N_t/2 \rfloor - 1$:

Let $i_1 = N_t/2 \cdot m - i_{ind}$

Let $i_2 = N_t/2 \cdot m + i_{ind}$

Let $ind31 = (ind31_{curr} - i_{ind}) \pmod{N_t}$ (adjusted for negative results: if result is negative, add $N_t$)

Let $ind32 = (ind32_{curr} + i_{ind}) \pmod{N_t}$

$$R[i_1] = R[i_1] + F_{trans}[ind31] \cdot \Phi[i_{ind}]$$

$$R[i_2] = R[i_2] + F_{trans}[ind32] \cdot \Phi[i_{ind}]$$



The operations `ind31 -= 1` and `ind32 += 1` in the original code, as they were inside the loop, indicate that `ind31` and `ind32` are decrementing and incrementing *relative* indices (or iterating through a range of indices) within the $F_{trans}$ array for each $i_{ind}$. 

The modulo operator ensures they stay within $[0, N_t-1]$.

Finally, after the loop for $0 < m < N_f$:


$$R[N_t/2 \cdot m] = F_{trans}[(N_t/2 \cdot m) \pmod{N_t}] \cdot \Phi[0]$$



